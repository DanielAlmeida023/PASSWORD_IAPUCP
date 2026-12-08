"""
Entrenamiento 100 % desacoplado del módulo 00Z seguro para estación seca (`ZeroZStandaloneEnsemble`).

Entrena K semillas independientes de `ZeroZPhysBranch` EXCLUSIVAMENTE sobre horas `h == 0`:
  - `delta_w` congelado en 0 (identidad estricta en GFS bilineal: cero amplificación de caída de RH en julio).
  - Warm-start del sesgo estático con pesos de recencia (`recency-weights`, default `v8`).
  - Mini-CNN regularizada (`w0=24, dropout=0.25, wd=0.05`) sin tocar jamás los troncos 01Z..23Z.

Salidas:
  - CV 3 folds: `experiments/oof/oof_zeroz_standalone_42_fold{1,2,3}.npy` (predicción 00Z alineada a `val_mask`).
  - `--refit` : `experiments/refit/zeroz_standalone.pt`, `norm_zeroz_standalone.npz`, `pred_test_zeroz_standalone.npy`.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv import FOLD_WEIGHTS, cv_media_ponderada, fold_masks  # noqa: E402
from metrics import VARS, score_with_clim  # noqa: E402
from oof_io import save_oof, save_pred_test  # noqa: E402
from paths import DATA_DIR, OUT_DIR  # noqa: E402
from run_cv import load_data, parse_recency, recency_sample_weights  # noqa: E402
from seed import seed_everything  # noqa: E402
from train import extract_hour_utc, smooth_2d  # noqa: E402
from train_v7 import DIRECT_LAG_SETS, build_v7_temporal_and_spatial_features, prepare_split_tensors  # noqa: E402
from zero_z import ZeroZPhysBranch, ZeroZStandaloneEnsemble  # noqa: E402


def _train_single_branch(
    d: Dict,
    dem_delta_km_t: torch.Tensor,
    Ytr: np.ndarray,
    sw: np.ndarray,
    m0_tr: np.ndarray,
    device: str,
    seed: int,
    w0: int = 24,
    dropout: float = 0.25,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 2e-3,
    wd: float = 0.05,
    noise_std: float = 0.04,
) -> ZeroZPhysBranch:
    seed_everything(seed)
    br = ZeroZPhysBranch(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"], w0=w0, dropout=dropout,
    ).to(device)
    br.init_bias_from_train(
        torch.tensor(d["Wn"][m0_tr, 4], dtype=torch.float32),
        torch.tensor(Ytr[m0_tr], dtype=torch.float32),
        weights=torch.tensor(sw[m0_tr], dtype=torch.float32),
    )
    br.delta_w.requires_grad_(False)

    p_bias = [p for n, p in br.named_parameters() if n == "bias_00z_norm" and p.requires_grad]
    p_net = [p for n, p in br.named_parameters() if n != "bias_00z_norm" and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": p_net, "lr": lr, "weight_decay": wd},
        {"params": p_bias, "lr": lr * 0.25, "weight_decay": 0.0},
    ])
    steps_per_ep = max(1, int(np.ceil(len(m0_tr) / batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr, lr * 0.25], total_steps=epochs * steps_per_ep, pct_start=0.2,
    )
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        br.train()
        perm = rng.permutation(m0_tr)
        for s in range(0, len(perm), batch_size):
            b = perm[s : s + batch_size]
            xb = torch.tensor(d["Wn"][b, 4], dtype=torch.float32, device=device)
            gb = torch.tensor(d["Gn"][b], dtype=torch.float32, device=device)
            tb = torch.tensor(d["Tn"][b], dtype=torch.float32, device=device)
            yb = torch.tensor(Ytr[b], dtype=torch.float32, device=device)
            wb = torch.tensor(sw[b], dtype=torch.float32, device=device)
            if noise_std > 0:
                xb = xb + torch.randn_like(xb) * noise_std
            yp = br(xb, gb, tb)
            err_sq = ((yp - yb) ** 2).mean(dim=(1, 2))
            mse = (err_sq * wb[:, None]).sum(dim=0) / (wb.sum() + 1e-8)
            loss = (torch.sqrt(mse + 1e-6) / d["clim_rmse_trn_t"]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(br.parameters(), 2.0)
            opt.step()
            sched.step()
    br.eval()
    return br


def _build_and_train_ensemble(
    d: Dict,
    dem_delta_km_t: torch.Tensor,
    Ytr: np.ndarray,
    sw: np.ndarray,
    m0_tr: np.ndarray,
    seeds: Sequence[int],
    device: str,
    w0: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    noise_std: float,
    use_ridge: bool = False,
    ridge_rx: int = 80,
    ridge_ry: int = 80,
    ridge_lam: float = 1200.0,
    ridge_weight: float = 0.65,
) -> ZeroZStandaloneEnsemble:
    ens = ZeroZStandaloneEnsemble(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
        n_members=len(seeds), w0=w0, dropout=0.0,
        use_ridge=use_ridge, ridge_rx=ridge_rx, ridge_ry=ridge_ry, ridge_weight=ridge_weight,
    ).to(device)
    for idx, sd in enumerate(seeds):
        br = _train_single_branch(
            d, dem_delta_km_t, Ytr, sw, m0_tr, device, seed=int(sd),
            w0=w0, dropout=dropout, epochs=epochs, batch_size=batch_size, lr=lr, wd=wd, noise_std=noise_std,
        )
        ens.branches[idx].load_state_dict(br.state_dict(), strict=True)
    if use_ridge and ens.ridge_branch is not None:
        ens.ridge_branch.fit_closed_form(
            torch.tensor(d["Wn"][m0_tr, 4], dtype=torch.float32),
            torch.tensor(d["Gn"][m0_tr], dtype=torch.float32),
            torch.tensor(d["Tn"][m0_tr], dtype=torch.float32),
            torch.tensor(Ytr[m0_tr], dtype=torch.float32),
            weights=torch.tensor(sw[m0_tr], dtype=torch.float32),
            lam=ridge_lam,
        )
    ens.eval()
    return ens


@torch.no_grad()
def _predict_00z_module(ens: ZeroZStandaloneEnsemble, Wn: np.ndarray, Gn: np.ndarray, Tn: np.ndarray, device: str) -> np.ndarray:
    ens.eval()
    preds = []
    bs = 32
    for s in range(0, len(Wn), bs):
        xb = torch.tensor(Wn[s : s + bs, 4], dtype=torch.float32, device=device)
        gb = torch.tensor(Gn[s : s + bs], dtype=torch.float32, device=device)
        tb = torch.tensor(Tn[s : s + bs], dtype=torch.float32, device=device)
        y = ens(xb, gb, tb).cpu().numpy()
        y[..., 0] = np.clip(y[..., 0], 0.0, 100.0)
        preds.append(y)
    return np.concatenate(preds, axis=0).astype(np.float32)


def run(args) -> Dict:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    seeds = [int(x) for x in args.seeds.split(",")]
    out_dir = Path(args.out_dir)
    oof_dir = out_dir / "oof"
    Xtr, Ytr, ttr, st, _, _ = load_data(args)
    dem = st["dem"].astype(np.float32)
    dem_delta_km_t = torch.tensor(((dem - smooth_2d(dem, k=9)) / 1000.0).astype(np.float32), device=device)
    hrs = extract_hour_utc(ttr)
    month_map = parse_recency(args.recency_weights)
    folds = [int(k) for k in args.folds.split(",")]

    fold_scores = {}
    member_name = args.tag or ("zeroz_hybrid" if args.with_ridge else "zeroz_standalone")
    for k in folds:
        t0 = time.time()
        trn_mask, val_mask = fold_masks(ttr, k)
        d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, val_mask, device, lag_set=args.lags)
        sw = recency_sample_weights(ttr, trn_mask, month_map)
        m0_tr = np.where(trn_mask & (hrs == 0))[0]
        ens = _build_and_train_ensemble(
            d, dem_delta_km_t, Ytr, sw, m0_tr, seeds, device,
            w0=args.w0, dropout=args.dropout, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, wd=args.wd, noise_std=args.noise_std,
            use_ridge=args.with_ridge, ridge_rx=args.ridge_rx, ridge_ry=args.ridge_ry,
            ridge_lam=args.ridge_lam, ridge_weight=args.ridge_weight,
        )
        val_idx = np.where(val_mask)[0]
        pred_val = _predict_00z_module(ens, d["Wn"][val_idx], d["Gn"][val_idx], d["Tn"][val_idx], device)
        save_oof(pred_val, ttr[val_idx], member_name, seeds[0], k, oof_dir)
        sc = score_with_clim(pred_val, Ytr[val_idx], ttr[val_idx], d["clim_trn"], hours=(0,))
        fold_scores[k] = sc["score"]
        print(
            f"[{member_name}] fold{k}: 00Z_skill={sc['score']:.4f} | "
            + " ".join(f"{v}={sc['skill'][v]:.3f}" for v in VARS)
            + f" | {time.time() - t0:.1f}s"
        )
    cv_00z = cv_media_ponderada(fold_scores)
    print(f"[{member_name}] 00Z cv_media={cv_00z:.4f} | seeds={seeds}")
    return {"cv_00z": cv_00z, "folds": fold_scores, "seeds": seeds, "member": member_name}


def run_refit(args) -> Dict:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    seeds = [int(x) for x in args.seeds.split(",")]
    out_dir = Path(args.out_dir)
    refit_dir = out_dir / "refit"
    refit_dir.mkdir(parents=True, exist_ok=True)
    member_name = args.tag or ("zeroz_hybrid" if args.with_ridge else "zeroz_standalone")

    Xtr, Ytr, ttr, st, Xte, tte = load_data(args, need_test=True)
    trn_mask = np.ones(len(ttr), dtype=bool)
    log_mask = trn_mask.copy()
    dem = st["dem"].astype(np.float32)
    dem_delta_km_t = torch.tensor(((dem - smooth_2d(dem, k=9)) / 1000.0).astype(np.float32), device=device)
    hrs = extract_hour_utc(ttr)
    d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, log_mask, device, lag_set=args.lags)
    sw = recency_sample_weights(ttr, trn_mask, parse_recency(args.recency_weights))
    m0_tr = np.where(trn_mask & (hrs == 0))[0]

    t0 = time.time()
    ens = _build_and_train_ensemble(
        d, dem_delta_km_t, Ytr, sw, m0_tr, seeds, device,
        w0=args.w0, dropout=args.dropout, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, wd=args.wd, noise_std=args.noise_std,
        use_ridge=args.with_ridge, ridge_rx=args.ridge_rx, ridge_ry=args.ridge_ry,
        ridge_lam=args.ridge_lam, ridge_weight=args.ridge_weight,
    )
    W, M24, S24, GRAD, TD = build_v7_temporal_and_spatial_features(Xte, tte, lag_set=args.lags)
    Wn_te = ((W - d["mu_x"]) / d["sd_x"]).astype(np.float32)
    Gn_te = ((GRAD - d["mu_grad"]) / d["sd_grad"]).astype(np.float32)
    Tn_te = ((TD - d["mu_td"]) / d["sd_td"]).astype(np.float32)
    pred_te = _predict_00z_module(ens, Wn_te, Gn_te, Tn_te, device)
    assert not np.isnan(pred_te).any(), f"NaN en pred_test {member_name}"

    p_model = refit_dir / f"{member_name}.pt"
    p_norm = refit_dir / f"norm_{member_name}.npz"
    p_pred = save_pred_test(pred_te, tte, member_name, seeds[0], refit_dir)
    torch.save({k: v.detach().cpu() for k, v in ens.state_dict().items()}, p_model)
    np.savez_compressed(
        p_norm,
        mu_x=d["mu_x"], sd_x=d["sd_x"], mu_td=np.array(d["mu_td"], np.float32), sd_td=np.array(d["sd_td"], np.float32),
        mu_grad=d["mu_grad"], sd_grad=d["sd_grad"], clim_trn=d["clim_trn"], anom_sd=d["anom_sd"],
        lag_set=np.array(args.lags), n_members=np.array(len(seeds)), w0=np.array(args.w0),
        seeds=np.array(seeds), pred_test_file=np.array(p_pred.name),
        member_name=np.array(member_name), use_ridge=np.array(bool(args.with_ridge)),
        ridge_rx=np.array(int(args.ridge_rx)), ridge_ry=np.array(int(args.ridge_ry)),
        ridge_lam=np.array(float(args.ridge_lam)), ridge_weight=np.array(float(args.ridge_weight)),
    )
    print(f"[{member_name} refit] listo en {time.time() - t0:.1f}s -> {p_model}, {p_pred}")
    return {"model": str(p_model), "norm": str(p_norm), "pred_test": str(p_pred)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CV / refit 100 % del módulo 00Z desacoplado ZeroZStandaloneEnsemble")
    p.add_argument("--seeds", default="42,102,203")
    p.add_argument("--w0", type=int, default=24)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--noise-std", type=float, default=0.04)
    p.add_argument("--with-ridge", action="store_true", help="añade ZeroZRidgeBranch cerrada sobre t=00Z")
    p.add_argument("--ridge-rx", type=int, default=80)
    p.add_argument("--ridge-ry", type=int, default=80)
    p.add_argument("--ridge-lam", type=float, default=1200.0)
    p.add_argument("--ridge-weight", type=float, default=0.65)
    p.add_argument("--tag", default="")
    p.add_argument("--recency-weights", default="v8")
    p.add_argument("--lags", choices=sorted(DIRECT_LAG_SETS), default="default")
    p.add_argument("--folds", default="1,2,3")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-real", action="store_true")
    return p


def main(argv=None) -> Dict:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.epochs, args.cpu, args.seeds = 2, True, "42"
        args.ridge_rx, args.ridge_ry = min(args.ridge_rx, 8), min(args.ridge_ry, 8)
        if args.out_dir is None:
            args.out_dir = tempfile.mkdtemp(prefix="zeroz_smoke_")
    if args.out_dir is None:
        args.out_dir = str(OUT_DIR)
    return run_refit(args) if args.refit else run(args)


if __name__ == "__main__":
    main()
