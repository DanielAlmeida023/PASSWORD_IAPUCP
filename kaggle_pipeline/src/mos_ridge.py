"""
Modelo Sinóptico Lineal Ortogonal: Residual Dual-SVD Ridge MOS (`ResidualDualSVDMOS`).

Un paradigma completamente distinto a las redes convolucionales/FNO/Atención:
  1. Ancla física Bias-Corrected GFS: `GFS_bil(t) + bc_bias[h]` (pendiente 1.0 sobre GFS -> extrapola 1:1
     al régimen seco de julio-agosto, cero fuga de validación).
  2. Vector sinóptico completo en 17x13 (t, wspd, presión de vapor e_v, t-3, t+3, M24, GRAD, TD +
     lags y S24 agregados en 6x5 -> 6,725 features).
  3. Compresión Dual-SVD (`rx=256` PCA en X, `ry=128` EOFs en Y_res estandarizado) + Ridge cerrado por
     hora UTC (con pooling ponderado ±1h para 01..23Z, y puro h==0 para 00Z): ~8 MB en fp16 (~16 MB fp32),
     inferencia CPU < 0.05 s, 100 % embebible como un miembro estándar de `EnsembleVN` (`models/modelo.pt`).

Uso:
  python kaggle_pipeline/src/mos_ridge.py                    # CV 3 folds -> experiments/oof/
  python kaggle_pipeline/src/mos_ridge.py --refit            # refit 100 % -> experiments/refit/
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv import FOLD_WEIGHTS, cv_media_ponderada, fold_masks  # noqa: E402
from metrics import VARS, format_score, kaggle_like_score  # noqa: E402
from oof_io import save_oof, save_pred_test  # noqa: E402
from paths import DATA_DIR, OUT_DIR, data_file  # noqa: E402
from registro import append_registro, git_commit_short  # noqa: E402
from train import extract_hour_utc  # noqa: E402
from train_v7 import LAG_SETS, build_v7_temporal_and_spatial_features, prepare_split_tensors  # noqa: E402

SYN_DIM = 6725  # 884*4 + 221*2 + 1326 + 221 + 9*120 + 120 = 6725


def extract_synoptic_features_torch(
    w_norm: torch.Tensor,      # (B, 9, 17, 13, 4)
    m24_norm: torch.Tensor,    # (B, 17, 13, 4)
    s24_norm: torch.Tensor,    # (B, 17, 13, 4)
    grad_norm: torch.Tensor,   # (B, 6, 17, 13)
    td_norm: torch.Tensor,     # (B, 1, 17, 13)
    mu_x: torch.Tensor,
    sd_x: torch.Tensor,
) -> torch.Tensor:
    """Construye el vector sinóptico (B, 6725) diferenciable/puro PyTorch desde tensores normalizados."""
    B = w_norm.shape[0]
    xt_phys = w_norm[:, 4] * sd_x + mu_x  # (B, 17, 13, 4)
    wspd = torch.sqrt(xt_phys[..., 2:3] ** 2 + xt_phys[..., 3:4] ** 2 + 1e-6)
    t_c = torch.clamp(xt_phys[..., 1:2] - 273.15, -60.0, 60.0)
    rh_c = torch.clamp(xt_phys[..., 0:1], 1.0, 100.0)
    e_v = (rh_c / 100.0) * 6.112 * torch.exp((17.67 * t_c) / (t_c + 243.5))

    # Pooling espacial 6x5 sobre los 9 lags y S24 (en espacio normalizado, invariante a escala)
    w_lag = w_norm.reshape(B * 9, 17, 13, 4).permute(0, 3, 1, 2)
    w_pool = F.adaptive_avg_pool2d(w_lag, (6, 5)).permute(0, 2, 3, 1).reshape(B, -1)
    s_pool = F.adaptive_avg_pool2d(s24_norm.permute(0, 3, 1, 2), (6, 5)).permute(0, 2, 3, 1).reshape(B, -1)

    return torch.cat(
        [
            w_norm[:, 4].reshape(B, -1),   # 884
            wspd.reshape(B, -1),           # 221
            e_v.reshape(B, -1),            # 221
            w_norm[:, 2].reshape(B, -1),   # 884 (t-3)
            w_norm[:, 6].reshape(B, -1),   # 884 (t+3)
            m24_norm.reshape(B, -1),       # 884
            grad_norm.reshape(B, -1),      # 1326
            td_norm.reshape(B, -1),        # 221
            w_pool,                        # 1080
            s_pool,                        # 120
        ],
        dim=1,
    )


class ResidualDualSVDMOS(nn.Module):
    """
    Miembro ortogonal lineal-sinóptico embebible en EnsembleVN (`arch='mos_ridge'`).
    Todos sus pesos son buffers/parámetros de PyTorch -> 100 % compatible con `models/modelo.pt`
    y `app/inti_inference.py` (cero dependencias externas).
    """

    def __init__(
        self,
        grid: torch.Tensor,
        topo_features: torch.Tensor,
        lapse_delta_norm: torch.Tensor,
        dem_delta_km: torch.Tensor,
        mu_x: torch.Tensor,
        sd_x: torch.Tensor,
        anom_sd: torch.Tensor,
        w: int = 256,
        dropout: float = 0.0,
        rx: int = 256,
        ry: int = 128,
        **kwargs,
    ):
        super().__init__()
        self.rx = int(rx)
        self.ry = int(ry)
        self.register_buffer("grid", grid)
        self.register_buffer("mu_x", mu_x)
        self.register_buffer("sd_x", sd_x)

        # Parámetros ajustados en forma cerrada (se almacenan como nn.Parameter para permitir fp16 si >95 MB)
        self.mu_syn = nn.Parameter(torch.zeros(1, SYN_DIM), requires_grad=False)
        self.sd_syn = nn.Parameter(torch.ones(1, SYN_DIM), requires_grad=False)
        self.px = nn.Parameter(torch.zeros(SYN_DIM, self.rx), requires_grad=False)
        self.by = nn.Parameter(torch.zeros(self.ry, 70 * 35 * 4), requires_grad=False)
        self.vsd = nn.Parameter(torch.ones(1, 1, 1, 4), requires_grad=False)
        self.bc_bias = nn.Parameter(torch.zeros(24, 70, 35, 4), requires_grad=False)
        self.mx_h = nn.Parameter(torch.zeros(24, self.rx), requires_grad=False)
        self.my_h = nn.Parameter(torch.zeros(24, self.ry), requires_grad=False)
        self.w_h = nn.Parameter(torch.zeros(24, self.rx, self.ry), requires_grad=False)

    @torch.no_grad()
    def fit_closed_form(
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
        lam: float = 3500.0,
        adj_weight: float = 0.45,
        device: str = "cpu",
    ) -> None:
        """Ajusta Dual-SVD Ridge MOS estrictamente sobre `trn_mask` (cero fuga)."""
        dev = torch.device(device)
        self.to(dev)
        itr = np.where(trn_mask)[0]
        N = len(itr)

        # Extraer features sinópticas en bloques para bajo uso de VRAM
        syn_chunks, xup_chunks = [], []
        for s in range(0, N, 128):
            sl = itr[s : s + 128]
            wb = torch.tensor(Wn[sl], dtype=torch.float32, device=dev)
            mb = torch.tensor(Mn[sl], dtype=torch.float32, device=dev)
            sb = torch.tensor(Sn[sl], dtype=torch.float32, device=dev)
            gb = torch.tensor(Gn[sl], dtype=torch.float32, device=dev)
            tb = torch.tensor(Tn[sl], dtype=torch.float32, device=dev)
            syn_chunks.append(extract_synoptic_features_torch(wb, mb, sb, gb, tb, self.mu_x, self.sd_x).cpu())
            xp = wb[:, 4] * self.sd_x + self.mu_x
            xu = F.grid_sample(
                xp.permute(0, 3, 1, 2), self.grid.expand(len(sl), -1, -1, -1), mode="bilinear", align_corners=True
            ).permute(0, 2, 3, 1)
            xup_chunks.append(xu.cpu())

        X_syn = torch.cat(syn_chunks, dim=0)  # (N, SYN_DIM) CPU float32
        X_up = torch.cat(xup_chunks, dim=0).numpy()  # (N, 70, 35, 4)
        Y_tr = Y_all[itr].astype(np.float32)
        h_tr = h_all[itr]
        sw = sample_weights[itr].astype(np.float32)

        mu_s = X_syn.mean(dim=0, keepdim=True)
        sd_s = X_syn.std(dim=0, keepdim=True) + 1e-5
        Xn = (X_syn - mu_s) / sd_s
        self.mu_syn.data.copy_(mu_s.to(dev))
        self.sd_syn.data.copy_(sd_s.to(dev))

        # 1) Sesgo estático Bias-Corrected GFS por hora UTC
        bc = np.zeros((24, 70, 35, 4), dtype=np.float32)
        for h in range(24):
            m = h_tr == h
            if m.any():
                w = sw[m][:, None, None, None]
                bc[h] = ((Y_tr[m] - X_up[m]) * w).sum(axis=0) / (w.sum() + 1e-8)
        self.bc_bias.data.copy_(torch.tensor(bc, dtype=torch.float32, device=dev))

        Y_res = Y_tr - (X_up + bc[h_tr])
        vsd = np.sqrt((Y_res ** 2).mean(axis=(0, 1, 2)) + 1e-6).astype(np.float32)
        self.vsd.data.copy_(torch.tensor(vsd.reshape(1, 1, 1, 4), dtype=torch.float32, device=dev))

        # 2) PCA sobre Xn (rx) y EOF sobre Y_res estandarizado (ry)
        eff_rx = min(self.rx, N - 1, SYN_DIM)
        eff_ry = min(self.ry, N - 1, 70 * 35 * 4)
        _, _, Vx = torch.svd_lowrank(Xn.to(dev), q=eff_rx, niter=4)
        Px = torch.zeros(SYN_DIM, self.rx, device=dev)
        Px[:, :eff_rx] = Vx
        self.px.data.copy_(Px)
        Zx = (Xn.to(dev) @ Px).cpu().numpy()  # (N, rx)

        Yr_n = (Y_res / vsd[None, None, None, :]).reshape(N, -1)
        _, _, Vy = torch.svd_lowrank(torch.tensor(Yr_n, dtype=torch.float32, device=dev), q=eff_ry, niter=4)
        By = torch.zeros(self.ry, 70 * 35 * 4, device=dev)
        By[:eff_ry] = Vy.T
        self.by.data.copy_(By)
        By_np = By.cpu().numpy()
        Zy = Yr_n @ By_np.T  # (N, ry)

        # 3) Ridge primal cerrado por hora UTC (rx x rx -> <1 ms por hora)
        mx_arr = np.zeros((24, self.rx), dtype=np.float32)
        my_arr = np.zeros((24, self.ry), dtype=np.float32)
        wh_arr = np.zeros((24, self.rx, self.ry), dtype=np.float32)
        eye = np.eye(self.rx, dtype=np.float64)
        for h in range(24):
            if h != 0 and adj_weight > 0:
                m = np.isin(h_tr, [(h - 1) % 24, h, (h + 1) % 24])
                if not m.any():
                    continue
                w = (sw[m] * np.where(h_tr[m] == h, 1.0, adj_weight)).astype(np.float64)
            else:
                m = h_tr == h
                if not m.any():
                    continue
                w = sw[m].astype(np.float64)
            Xm = Zx[m].astype(np.float64)
            Ym = Zy[m].astype(np.float64)
            ws = w.sum() + 1e-8
            mx = (Xm * w[:, None]).sum(axis=0, keepdims=True) / ws
            my = (Ym * w[:, None]).sum(axis=0, keepdims=True) / ws
            Xc = Xm - mx
            Yc = Ym - my
            G = (Xc * w[:, None]).T @ Xc + float(lam) * eye
            RHS = (Xc * w[:, None]).T @ Yc
            W_h = np.linalg.solve(G, RHS)
            mx_arr[h] = mx[0].astype(np.float32)
            my_arr[h] = my[0].astype(np.float32)
            wh_arr[h] = W_h.astype(np.float32)

        self.mx_h.data.copy_(torch.tensor(mx_arr, dtype=torch.float32, device=dev))
        self.my_h.data.copy_(torch.tensor(my_arr, dtype=torch.float32, device=dev))
        self.w_h.data.copy_(torch.tensor(wh_arr, dtype=torch.float32, device=dev))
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
        zx = ((syn - self.mu_syn) / self.sd_syn) @ self.px  # (B, rx)
        zc = zx - self.mx_h[h]
        # Producto batcheado por muestra según su hora h[b]: (B, rx) x (B, rx, ry) -> (B, ry)
        pred_c = self.my_h[h] + torch.einsum("br,bry->by", zc, self.w_h[h])
        pred_r = (pred_c @ self.by).reshape(B, 70, 35, 4) * self.vsd
        return x_up + self.bc_bias[h] + pred_r


@torch.no_grad()
def predict_mos(model: ResidualDualSVDMOS, Wn, Mn, Sn, Gn, Tn, h_all, device: str, bs: int = 32) -> np.ndarray:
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
    out_dir = Path(args.out_dir)
    oof_dir = out_dir / "oof"
    registro_path = Path(args.registro) if args.registro else out_dir / "registro.csv"
    member = f"mos-r{args.rx}y{args.ry}"
    folds = [int(k) for k in args.folds.split(",")]
    Xtr, Ytr, ttr, st, _, _ = load_data(args)
    dem = st["dem"].astype(np.float32)
    dem_delta_km_t = torch.zeros((70, 35), dtype=torch.float32, device=device)

    fold_res = {}
    for k in folds:
        t0 = time.time()
        trn_mask, val_mask = fold_masks(ttr, k)
        d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, val_mask, device, lag_set=args.lags)
        sw = recency_sample_weights(ttr, trn_mask, parse_recency(args.recency_weights))
        model = ResidualDualSVDMOS(
            d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
            d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"], rx=args.rx, ry=args.ry,
        ).to(device)
        model.fit_closed_form(
            d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
            trn_mask, sw, lam=args.lam, adj_weight=args.adj_weight, device=device,
        )
        oof = predict_mos(model, d["Wn"][val_mask], d["Mn"][val_mask], d["Sn"][val_mask], d["Gn"][val_mask], d["Tn"][val_mask], d["h_tr"][val_mask], device)
        p = save_oof(oof, ttr[val_mask], member, args.seed, k, oof_dir)
        res = kaggle_like_score(oof, Ytr[val_mask], ttr[val_mask], Ytr[trn_mask], ttr[trn_mask])
        res.update(best_ep=1, secs=round(time.time() - t0, 1), oof=str(p))
        fold_res[k] = res
        print(f"[mos_ridge] fold{k}: {format_score(res)} | {res['secs']}s -> {p}")

    cv_media = cv_media_ponderada({k: r["score"] for k, r in fold_res.items()})
    skill_media = {v: cv_media_ponderada({k: r["skill"][v] for k, r in fold_res.items()}) for v in VARS}
    print(f"[mos_ridge] {member} s{args.seed}: cv_media={cv_media:.4f} | " + " ".join(f"{v}={s:.4f}" for v, s in skill_media.items()))
    if not args.no_registro:
        append_registro({
            "id_exp": f"cv_{member}_s{args.seed}" + ("_SMOKE" if args.smoke else ""),
            "descripcion": f"CV DualSVD-MOS rx={args.rx} ry={args.ry} lam={args.lam} adj={args.adj_weight} rec={args.recency_weights}",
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
    out_dir = Path(args.out_dir)
    refit_dir = out_dir / "refit"
    refit_dir.mkdir(parents=True, exist_ok=True)
    member = f"mos-r{args.rx}y{args.ry}"

    Xtr, Ytr, ttr, st, Xte, tte = load_data(args, need_test=True)
    trn_mask = np.ones(len(ttr), dtype=bool)
    log_mask = trn_mask.copy()
    d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, log_mask, device, lag_set=args.lags)
    sw = recency_sample_weights(ttr, trn_mask, parse_recency(args.recency_weights))
    dem_delta_km_t = torch.zeros((70, 35), dtype=torch.float32, device=device)

    t0 = time.time()
    model = ResidualDualSVDMOS(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"], rx=args.rx, ry=args.ry,
    ).to(device)
    model.fit_closed_form(
        d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
        trn_mask, sw, lam=args.lam, adj_weight=args.adj_weight, device=device,
    )
    W, M24, S24, GRAD, TD = build_v7_temporal_and_spatial_features(Xte, tte, lag_set=args.lags)
    pred = predict_mos(
        model,
        ((W - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        ((M24 - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        (S24 / d["sd_x"]).astype(np.float32),
        ((GRAD - d["mu_grad"]) / d["sd_grad"]).astype(np.float32),
        ((TD - d["mu_td"]) / d["sd_td"]).astype(np.float32),
        extract_hour_utc(tte), device,
    )
    assert not np.isnan(pred).any(), "NaN en pred_test mos_ridge"

    p_pred = save_pred_test(pred, tte, member, args.seed, refit_dir)
    p_model = refit_dir / f"model_{member}_{args.seed}.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, p_model)
    np.savez_compressed(
        refit_dir / f"norm_{member}_{args.seed}.npz",
        mu_x=d["mu_x"], sd_x=d["sd_x"], mu_td=np.array(d["mu_td"], np.float32), sd_td=np.array(d["sd_td"], np.float32),
        mu_grad=d["mu_grad"], sd_grad=d["sd_grad"], clim_trn=d["clim_trn"], anom_sd=d["anom_sd"],
        arch=np.array("mos_ridge"), width=np.array(args.rx), epochs=np.array(1),
        mos_rx=np.array(args.rx), mos_ry=np.array(args.ry),
        lag_set=np.array(args.lags), lags=np.array(LAG_SETS[args.lags]["lags"]),
        lag_window=np.array(LAG_SETS[args.lags]["window"]), lag_causal=np.array(LAG_SETS[args.lags]["causal"]),
        topo_extra=np.array(False), wind_head=np.array(False),
        adaptive_anchor=np.array(False), bc_anchor=np.array(False), hour_film=np.array(False), zero_z=np.array(False),
    )
    print(f"[mos_ridge refit] listo en {time.time() - t0:.1f}s -> {p_pred}, {p_model}")
    return {"pred_test": str(p_pred), "model": str(p_model)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CV 3 folds / refit 100 % para ResidualDualSVDMOS")
    p.add_argument("--rx", type=int, default=256)
    p.add_argument("--ry", type=int, default=128)
    p.add_argument("--lam", type=float, default=3500.0)
    p.add_argument("--adj-weight", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=42)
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
        args.rx, args.ry, args.cpu = 16, 16, True
        if args.out_dir is None:
            args.out_dir = tempfile.mkdtemp(prefix="mos_smoke_")
    if args.out_dir is None:
        args.out_dir = str(OUT_DIR)
    return run_refit(args) if args.refit else run(args)


if __name__ == "__main__":
    main()
