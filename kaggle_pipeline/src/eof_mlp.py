"""
Miembro Ortogonal No Lineal sobre PCA Sinóptico y EOFs (`SynopticEOFResMLP`, `arch='eof_mlp'`).

Complementa a `mos_ridge.py` y las CNNs/FNOs:
  1. Misma ancla física segura en estación seca (`GFS_bil(t) + bc_bias[h]`) + PCA sinóptico (`rx=256`) +
     resúmenes globales (mean/std de campos, viento y anomalía diurna) + armónicos de hora UTC (24h, 12h).
  2. Skip lineal inicializado en solución Ridge cerrada + MLP residual fuertemente regularizado
     (LayerNorm + Dropout 0.40 + EMA + recencia) entrenado en espacio físico de píxeles con pérdida Skill.
  3. Promedia K semillas (`42,102,203`) dentro del propio `nn.Module` (~3.5 MB en fp16), 100 % PyTorch
     compatible con `EnsembleVN` (`models/modelo.pt`) y `app/inti_inference.py`.

Uso:
  python kaggle_pipeline/src/eof_mlp.py              # CV 3 folds -> experiments/oof/
  python kaggle_pipeline/src/eof_mlp.py --refit      # refit 100 % -> experiments/refit/
"""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv import cv_media_ponderada, fold_masks  # noqa: E402
from metrics import VARS, format_score, kaggle_like_score  # noqa: E402
from mos_ridge import SYN_DIM, extract_synoptic_features_torch  # noqa: E402
from oof_io import save_oof, save_pred_test  # noqa: E402
from paths import DATA_DIR, OUT_DIR  # noqa: E402
from registro import append_registro, git_commit_short  # noqa: E402
from seed import seed_everything  # noqa: E402
from train import extract_hour_utc  # noqa: E402
from train_v3 import update_ema  # noqa: E402
from train_v7 import LAG_SETS, build_v7_temporal_and_spatial_features, prepare_split_tensors  # noqa: E402

GS_DIM = 14  # mean(w_t)=4, std(w_t)=4, mean(wspd)=1, std(wspd)=1, mean(w_t - m24)=4
HOUR_DIM = 4


def _hour_harmonics(h: torch.Tensor) -> torch.Tensor:
    hf = h.to(dtype=torch.float32)
    a1 = (2.0 * np.pi / 24.0) * hf
    a2 = (4.0 * np.pi / 24.0) * hf
    return torch.stack([torch.sin(a1), torch.cos(a1), torch.sin(a2), torch.cos(a2)], dim=1)


def _global_summaries(w_t_norm: torch.Tensor, m24_norm: torch.Tensor, mu_x: torch.Tensor, sd_x: torch.Tensor) -> torch.Tensor:
    xp = w_t_norm * sd_x + mu_x
    wspd = torch.sqrt(xp[..., 2:3] ** 2 + xp[..., 3:4] ** 2 + 1e-6)
    return torch.cat(
        [
            w_t_norm.mean(dim=(1, 2)),
            w_t_norm.std(dim=(1, 2)),
            wspd.mean(dim=(1, 2)),
            wspd.std(dim=(1, 2)),
            (w_t_norm - m24_norm).mean(dim=(1, 2)),
        ],
        dim=-1,
    )


class _SingleEOFResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 384, dropout: float = 0.40):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.mlp(x)


class SynopticEOFResMLP(nn.Module):
    """Miembro ortogonal no lineal sobre PCs sinópticos y EOFs espaciales (`arch='eof_mlp'`)."""

    def __init__(
        self,
        grid: torch.Tensor,
        topo_features: torch.Tensor,
        lapse_delta_norm: torch.Tensor,
        dem_delta_km: torch.Tensor,
        mu_x: torch.Tensor,
        sd_x: torch.Tensor,
        anom_sd: torch.Tensor,
        w: int = 384,
        dropout: float = 0.40,
        rx: int = 256,
        ry: int = 128,
        n_seeds: int = 3,
        **kwargs,
    ):
        super().__init__()
        self.rx = int(rx)
        self.ry = int(ry)
        self.hidden = int(w)
        self.n_seeds = int(n_seeds)
        self.register_buffer("grid", grid)
        self.register_buffer("mu_x", mu_x)
        self.register_buffer("sd_x", sd_x)

        self.mu_syn = nn.Parameter(torch.zeros(1, SYN_DIM), requires_grad=False)
        self.sd_syn = nn.Parameter(torch.ones(1, SYN_DIM), requires_grad=False)
        self.px = nn.Parameter(torch.zeros(SYN_DIM, self.rx), requires_grad=False)
        self.zx_sd = nn.Parameter(torch.ones(1, self.rx), requires_grad=False)
        self.mu_gs = nn.Parameter(torch.zeros(1, GS_DIM), requires_grad=False)
        self.sd_gs = nn.Parameter(torch.ones(1, GS_DIM), requires_grad=False)
        self.by = nn.Parameter(torch.zeros(self.ry, 70 * 35 * 4), requires_grad=False)
        self.vsd = nn.Parameter(torch.ones(1, 1, 1, 4), requires_grad=False)
        self.bc_bias = nn.Parameter(torch.zeros(24, 70, 35, 4), requires_grad=False)

        in_dim = self.rx + GS_DIM + HOUR_DIM
        self.mlps = nn.ModuleList([_SingleEOFResMLP(in_dim, self.ry, hidden=self.hidden, dropout=dropout) for _ in range(self.n_seeds)])

    def fit_ensemble(
        self,
        Wn: np.ndarray,
        Mn: np.ndarray,
        Sn: np.ndarray,
        Gn: np.ndarray,
        Tn: np.ndarray,
        h_all: np.ndarray,
        Y_all: np.ndarray,
        trn_mask: np.ndarray,
        sample_weights: np.ndarray,
        clim_rmse_trn_t: torch.Tensor,
        seeds: Sequence[int] = (42, 102, 203),
        epochs: int = 24,
        batch_size: int = 64,
        wd: float = 0.06,
        lam_init: float = 1500.0,
        noise_std: float = 0.10,
        device: str = "cpu",
    ) -> None:
        dev = torch.device(device)
        self.to(dev)
        itr = np.where(trn_mask)[0]
        N = len(itr)

        syn_c, xup_c, gs_c = [], [], []
        with torch.no_grad():
            for s in range(0, N, 128):
                sl = itr[s : s + 128]
                wb = torch.tensor(Wn[sl], dtype=torch.float32, device=dev)
                mb = torch.tensor(Mn[sl], dtype=torch.float32, device=dev)
                sb = torch.tensor(Sn[sl], dtype=torch.float32, device=dev)
                gb = torch.tensor(Gn[sl], dtype=torch.float32, device=dev)
                tb = torch.tensor(Tn[sl], dtype=torch.float32, device=dev)
                syn_c.append(extract_synoptic_features_torch(wb, mb, sb, gb, tb, self.mu_x, self.sd_x).cpu())
                gs_c.append(_global_summaries(wb[:, 4], mb, self.mu_x, self.sd_x).cpu())
                xp = wb[:, 4] * self.sd_x + self.mu_x
                xu = F.grid_sample(
                    xp.permute(0, 3, 1, 2), self.grid.expand(len(sl), -1, -1, -1), mode="bilinear", align_corners=True
                ).permute(0, 2, 3, 1)
                xup_c.append(xu.cpu())

        X_syn = torch.cat(syn_c, dim=0)
        Gs_tr = torch.cat(gs_c, dim=0).to(dev)
        X_up = torch.cat(xup_c, dim=0).numpy()
        Y_tr = Y_all[itr].astype(np.float32)
        h_tr = h_all[itr]
        sw = sample_weights[itr].astype(np.float32)

        mu_s = X_syn.mean(dim=0, keepdim=True)
        sd_s = X_syn.std(dim=0, keepdim=True) + 1e-5
        Xn = (X_syn - mu_s) / sd_s
        self.mu_syn.data.copy_(mu_s.to(dev))
        self.sd_syn.data.copy_(sd_s.to(dev))

        mu_g = Gs_tr.mean(dim=0, keepdim=True)
        sd_g = Gs_tr.std(dim=0, keepdim=True) + 1e-5
        self.mu_gs.data.copy_(mu_g)
        self.sd_gs.data.copy_(sd_g)

        bc = np.zeros((24, 70, 35, 4), dtype=np.float32)
        for h in range(24):
            m = h_tr == h
            if m.any():
                w = sw[m][:, None, None, None]
                bc[h] = ((Y_tr[m] - X_up[m]) * w).sum(axis=0) / (w.sum() + 1e-8)
        self.bc_bias.data.copy_(torch.tensor(bc, dtype=torch.float32, device=dev))

        Y_res = Y_tr - (X_up + bc[h_tr])
        vsd = np.sqrt((Y_res ** 2).mean(axis=(0, 1, 2)) + 1e-6).astype(np.float32)
        vsd_t = torch.tensor(vsd.reshape(1, 1, 1, 4), dtype=torch.float32, device=dev)
        self.vsd.data.copy_(vsd_t)

        eff_rx = min(self.rx, N - 1, SYN_DIM)
        eff_ry = min(self.ry, N - 1, 70 * 35 * 4)
        _, _, Vx = torch.svd_lowrank(Xn.to(dev), q=eff_rx, niter=4)
        Px = torch.zeros(SYN_DIM, self.rx, device=dev)
        Px[:, :eff_rx] = Vx
        self.px.data.copy_(Px)
        Zx = Xn.to(dev) @ Px
        zx_sd = Zx.std(dim=0, keepdim=True) + 1e-5
        self.zx_sd.data.copy_(zx_sd)

        Yr_n = (Y_res / vsd[None, None, None, :]).reshape(N, -1)
        _, _, Vy = torch.svd_lowrank(torch.tensor(Yr_n, dtype=torch.float32, device=dev), q=eff_ry, niter=4)
        By = torch.zeros(self.ry, 70 * 35 * 4, device=dev)
        By[:eff_ry] = Vy.T
        self.by.data.copy_(By)

        Fin_tr = torch.cat([
            Zx / zx_sd,
            (Gs_tr - mu_g) / sd_g,
            _hour_harmonics(torch.tensor(h_tr, dtype=torch.long, device=dev)),
        ], dim=1)

        # Inicialización lineal cerrada (Ridge) para el atajo `lin`
        Zy_np = Yr_n @ By.detach().cpu().numpy().T
        Fn = Fin_tr.detach().cpu().numpy().astype(np.float64)
        wn = sw.astype(np.float64)
        ws = wn.sum() + 1e-8
        mxf, myf = (Fn * wn[:, None]).sum(0, keepdims=True) / ws, (Zy_np * wn[:, None]).sum(0, keepdims=True) / ws
        Xc, Yc = Fn - mxf, Zy_np - myf
        W_lin = np.linalg.solve((Xc * wn[:, None]).T @ Xc + float(lam_init) * np.eye(Fn.shape[1]), (Xc * wn[:, None]).T @ Yc)
        b_lin = (myf - mxf @ W_lin)[0]

        y_res_t = torch.tensor(Y_res, dtype=torch.float32, device=dev)
        wb_t = torch.tensor(sw, dtype=torch.float32, device=dev)
        clim_t = clim_rmse_trn_t.to(dev)

        assert len(seeds) == self.n_seeds, f"len(seeds)={len(seeds)} != n_seeds={self.n_seeds}"
        for idx_s, sd in enumerate(seeds):
            seed_everything(int(sd))
            net = self.mlps[idx_s]
            with torch.no_grad():
                net.lin.weight.copy_(torch.tensor(W_lin.T, dtype=torch.float32, device=dev))
                net.lin.bias.copy_(torch.tensor(b_lin, dtype=torch.float32, device=dev))
            ema = copy.deepcopy(net)
            opt = torch.optim.AdamW([
                {"params": net.lin.parameters(), "lr": 4e-4, "weight_decay": 0.02},
                {"params": net.mlp.parameters(), "lr": 1.2e-3, "weight_decay": wd},
            ])
            steps = max(1, (N + batch_size - 1) // batch_size) * epochs
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[4e-4, 1.2e-3], total_steps=steps, pct_start=0.2)
            rng = np.random.default_rng(int(sd))
            for _ in range(epochs):
                net.train()
                perm = rng.permutation(N)
                for s in range(0, N, batch_size):
                    b = torch.tensor(perm[s : s + batch_size], dtype=torch.long, device=dev)
                    xb = Fin_tr[b]
                    if noise_std > 0:
                        xb = xb + torch.randn_like(xb) * noise_std
                    zy_p = net(xb)
                    pred_res = (zy_p @ By).reshape(-1, 70, 35, 4) * vsd_t
                    err_sq = ((pred_res - y_res_t[b]) ** 2).mean(dim=(1, 2))
                    wt = wb_t[b]
                    w_mse = (err_sq * wt[:, None]).sum(dim=0) / (wt.sum() + 1e-8)
                    loss = (torch.sqrt(w_mse + 1e-6) / clim_t).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    update_ema(ema, net, decay=0.985)
            net.load_state_dict(ema.state_dict(), strict=True)
            net.eval()
        self.eval()

    def forward(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        B = w_norm.shape[0]
        xt_phys = w_norm[:, 4] * self.sd_x + self.mu_x
        x_up = F.grid_sample(
            xt_phys.permute(0, 3, 1, 2),
            self.grid.expand(B, -1, -1, -1),
            mode="bilinear",
            align_corners=True,
        ).permute(0, 2, 3, 1)

        syn = extract_synoptic_features_torch(w_norm, m24_norm, s24_norm, grad_norm, td_norm, self.mu_x, self.sd_x)
        zx = (((syn - self.mu_syn) / self.sd_syn) @ self.px) / self.zx_sd
        gs = (_global_summaries(w_norm[:, 4], m24_norm, self.mu_x, self.sd_x) - self.mu_gs) / self.sd_gs
        fin = torch.cat([zx, gs, _hour_harmonics(h)], dim=1)

        zy = None
        for net in self.mlps:
            z = net(fin)
            zy = z if zy is None else zy + z
        zy = zy / float(self.n_seeds)
        pred_r = (zy @ self.by).reshape(B, 70, 35, 4) * self.vsd
        return x_up + self.bc_bias[h] + pred_r


@torch.no_grad()
def predict_eof_mlp(model: SynopticEOFResMLP, Wn, Mn, Sn, Gn, Tn, h_all, device: str, bs: int = 32) -> np.ndarray:
    model.eval()
    preds = []
    for s in range(0, len(Wn), bs):
        sl = slice(s, s + bs)
        y = model(
            torch.tensor(Wn[sl], dtype=torch.float32, device=device),
            torch.tensor(Mn[sl], dtype=torch.float32, device=device),
            torch.tensor(Sn[sl], dtype=torch.float32, device=device),
            torch.tensor(Gn[sl], dtype=torch.float32, device=device),
            torch.tensor(Tn[sl], dtype=torch.float32, device=device),
            torch.tensor(h_all[sl], dtype=torch.long, device=device),
        ).cpu().numpy()
        y[..., 0] = np.clip(y[..., 0], 0.0, 100.0)
        preds.append(y)
    return np.concatenate(preds, axis=0).astype(np.float32)


def run(args) -> Dict:
    from run_cv import load_data, parse_recency, recency_sample_weights

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    seeds = [int(x) for x in args.seeds.split(",")]
    out_dir = Path(args.out_dir)
    oof_dir = out_dir / "oof"
    registro_path = Path(args.registro) if args.registro else out_dir / "registro.csv"
    member = f"eof-mlp-r{args.rx}y{args.ry}"
    folds = [int(k) for k in args.folds.split(",")]
    Xtr, Ytr, ttr, st, _, _ = load_data(args)
    dem_delta_km_t = torch.zeros((70, 35), dtype=torch.float32, device=device)

    fold_res = {}
    for k in folds:
        t0 = time.time()
        trn_mask, val_mask = fold_masks(ttr, k)
        d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, val_mask, device, lag_set=args.lags)
        sw = recency_sample_weights(ttr, trn_mask, parse_recency(args.recency_weights))
        model = SynopticEOFResMLP(
            d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
            d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
            w=args.hidden, dropout=args.dropout, rx=args.rx, ry=args.ry, n_seeds=len(seeds),
        ).to(device)
        model.fit_ensemble(
            d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
            trn_mask, sw, d["clim_rmse_trn_t"], seeds=seeds, epochs=args.epochs,
            wd=args.wd, lam_init=args.lam_init, device=device,
        )
        oof = predict_eof_mlp(model, d["Wn"][val_mask], d["Mn"][val_mask], d["Sn"][val_mask], d["Gn"][val_mask], d["Tn"][val_mask], d["h_tr"][val_mask], device)
        p = save_oof(oof, ttr[val_mask], member, seeds[0], k, oof_dir)
        res = kaggle_like_score(oof, Ytr[val_mask], ttr[val_mask], Ytr[trn_mask], ttr[trn_mask])
        res.update(best_ep=args.epochs, secs=round(time.time() - t0, 1), oof=str(p))
        fold_res[k] = res
        print(f"[eof_mlp] fold{k}: {format_score(res)} | {res['secs']}s -> {p}")

    cv_media = cv_media_ponderada({k: r["score"] for k, r in fold_res.items()})
    skill_media = {v: cv_media_ponderada({k: r["skill"][v] for k, r in fold_res.items()}) for v in VARS}
    print(f"[eof_mlp] {member} s{seeds[0]}: cv_media={cv_media:.4f} | " + " ".join(f"{v}={s:.4f}" for v, s in skill_media.items()))
    if not args.no_registro:
        append_registro({
            "id_exp": f"cv_{member}_s{seeds[0]}" + ("_SMOKE" if args.smoke else ""),
            "descripcion": f"CV SynopticEOFResMLP rx={args.rx} ry={args.ry} h={args.hidden} ep={args.epochs} do={args.dropout} wd={args.wd} seeds={seeds}",
            "cv_fold1": fold_res.get(1, {}).get("score"),
            "cv_fold2": fold_res.get(2, {}).get("score"),
            "cv_fold3": fold_res.get(3, {}).get("score"),
            "cv_media": cv_media,
            **{f"skill_{v}": skill_media[v] for v in VARS},
            "commit": git_commit_short(),
        }, registro_path)
    return {"member": member, "cv_media": cv_media, "folds": fold_res}


def run_refit(args) -> Dict:
    from run_cv import load_data, parse_recency, recency_sample_weights

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    seeds = [int(x) for x in args.seeds.split(",")]
    out_dir = Path(args.out_dir)
    refit_dir = out_dir / "refit"
    refit_dir.mkdir(parents=True, exist_ok=True)
    member = f"eof-mlp-r{args.rx}y{args.ry}"

    Xtr, Ytr, ttr, st, Xte, tte = load_data(args, need_test=True)
    trn_mask = np.ones(len(ttr), dtype=bool)
    d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, trn_mask.copy(), device, lag_set=args.lags)
    sw = recency_sample_weights(ttr, trn_mask, parse_recency(args.recency_weights))
    dem_delta_km_t = torch.zeros((70, 35), dtype=torch.float32, device=device)

    t0 = time.time()
    model = SynopticEOFResMLP(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
        w=args.hidden, dropout=args.dropout, rx=args.rx, ry=args.ry, n_seeds=len(seeds),
    ).to(device)
    model.fit_ensemble(
        d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
        trn_mask, sw, d["clim_rmse_trn_t"], seeds=seeds, epochs=args.epochs,
        wd=args.wd, lam_init=args.lam_init, device=device,
    )
    W, M24, S24, GRAD, TD = build_v7_temporal_and_spatial_features(Xte, tte, lag_set=args.lags)
    pred = predict_eof_mlp(
        model,
        ((W - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        ((M24 - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        (S24 / d["sd_x"]).astype(np.float32),
        ((GRAD - d["mu_grad"]) / d["sd_grad"]).astype(np.float32),
        ((TD - d["mu_td"]) / d["sd_td"]).astype(np.float32),
        extract_hour_utc(tte), device,
    )
    assert not np.isnan(pred).any(), "NaN en pred_test eof_mlp"

    p_pred = save_pred_test(pred, tte, member, seeds[0], refit_dir)
    p_model = refit_dir / f"model_{member}_{seeds[0]}.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, p_model)
    np.savez_compressed(
        refit_dir / f"norm_{member}_{seeds[0]}.npz",
        mu_x=d["mu_x"], sd_x=d["sd_x"], mu_td=np.array(d["mu_td"], np.float32), sd_td=np.array(d["sd_td"], np.float32),
        mu_grad=d["mu_grad"], sd_grad=d["sd_grad"], clim_trn=d["clim_trn"], anom_sd=d["anom_sd"],
        arch=np.array("eof_mlp"), width=np.array(args.hidden), epochs=np.array(args.epochs),
        mos_rx=np.array(args.rx), mos_ry=np.array(args.ry), eof_n_seeds=np.array(len(seeds)),
        lag_set=np.array(args.lags), lags=np.array(LAG_SETS[args.lags]["lags"]),
        lag_window=np.array(LAG_SETS[args.lags]["window"]), lag_causal=np.array(LAG_SETS[args.lags]["causal"]),
        topo_extra=np.array(False), wind_head=np.array(False),
        adaptive_anchor=np.array(False), bc_anchor=np.array(False), hour_film=np.array(False), zero_z=np.array(False),
    )
    print(f"[eof_mlp refit] listo en {time.time() - t0:.1f}s -> {p_pred}, {p_model}")
    return {"pred_test": str(p_pred), "model": str(p_model)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CV 3 folds / refit 100 % para SynopticEOFResMLP")
    p.add_argument("--rx", type=int, default=256)
    p.add_argument("--ry", type=int, default=128)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.40)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--wd", type=float, default=0.06)
    p.add_argument("--lam-init", type=float, default=1500.0)
    p.add_argument("--seeds", default="42,102,203")
    p.add_argument("--recency-weights", default="v8")
    p.add_argument("--lags", choices=sorted(LAG_SETS), default="default")
    p.add_argument("--folds", default="1,2,3")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--registro", default=None)
    p.add_argument("--no-registro", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-real", action="store_true")
    return p


def main(argv=None) -> Dict:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.rx, args.ry, args.hidden, args.epochs, args.seeds, args.cpu = 16, 12, 32, 2, "42", True
        if args.out_dir is None:
            args.out_dir = tempfile.mkdtemp(prefix="eof_mlp_smoke_")
    if args.out_dir is None:
        args.out_dir = str(OUT_DIR)
    return run_refit(args) if args.refit else run(args)


if __name__ == "__main__":
    main()
