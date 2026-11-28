"""
CV temporal de 3 folds y refit 100 % para la suite 2.5D Diaria [00Z..23Z] + Rama Física 00Z.

Entrena días UTC completos [00Z..23Z] estrictamente dentro de `trn_mask` (cero cruce del reset
23Z->00Z, cero fuga hacia el gap o val), con pérdida desacoplada para `h == 0` (peso 1/8 = exacto
Kaggle) y `h != 0` (peso 7/8 = spin-up mesoescala 01Z..23Z).

Soporta:
  - 4 familias: daily_sequnet, daily_seqcnx, daily_seqaxial, daily_seqfno
  - Same-Day MixUp opcional (--mixup-alpha, mezcla pares de días completos preserving hora UTC 0..23!)
  - AdaptivePhysicalAnchor opcional (--adaptive-anchor)
  - Guardado estándar de OOF (`experiments/oof/`) compatible con `blend.py` y refits (`experiments/refit/`)
    compatibles con `export_ensemble.py`, `EnsembleVN` y `app/inti_inference.py`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv import FOLD_WEIGHTS, cv_media_ponderada, fold_masks, get_fold  # noqa: E402
from daily_seq_model import (  # noqa: E402
    DAILY_SEQ_CLASSES,
    predict_daily_seq_v8,
    split_daily_runs,
)
from metrics import VARS, format_score, kaggle_like_score  # noqa: E402
from oof_io import save_oof, save_pred_test  # noqa: E402
from paths import DATA_DIR, OUT_DIR, data_file  # noqa: E402
from registro import append_registro, git_commit_short  # noqa: E402
from run_cv import load_data, parse_recency, recency_sample_weights  # noqa: E402
from seed import seed_everything  # noqa: E402
from train import evaluate_skill_score, smooth_2d  # noqa: E402
from train_v3 import update_ema  # noqa: E402
from train_v7 import LAG_SETS, build_v7_temporal_and_spatial_features, prepare_split_tensors  # noqa: E402

DAILY_DEFAULTS: Dict[str, Dict] = {
    "daily_sequnet": dict(w=64, dropout=0.14, lr=1.5e-3, wd=1.5e-2, noise=0.040, seed=42),
    "daily_seqcnx": dict(w=64, dropout=0.14, lr=1.5e-3, wd=1.5e-2, noise=0.045, seed=42),
    "daily_seqaxial": dict(w=64, dropout=0.14, lr=1.5e-3, wd=1.5e-2, noise=0.040, seed=42),
    "daily_seqfno": dict(w=32, dropout=0.16, lr=1.8e-3, wd=2.0e-2, noise=0.045, seed=42),
}


def build_daily_train_runs(times: np.ndarray, trn_mask: np.ndarray) -> List[np.ndarray]:
    """Lista de corridas diarias (índices globales en `times`) estrictamente dentro de `trn_mask`."""
    idx_trn = np.where(trn_mask)[0]
    if len(idx_trn) == 0:
        return []
    t_sub = np.asarray(times)[idx_trn].astype(str)
    local_runs = split_daily_runs(t_sub, max_gap_h=4)
    return [idx_trn[r] for r in local_runs if len(r) >= 2]


def _compute_daily_loss(
    y_pred: torch.Tensor,
    yb: torch.Tensor,
    wb: torch.Tensor,
    hb: torch.Tensor,
    clim_rmse_trn_t: torch.Tensor,
    w00z: float = 0.125,
) -> torch.Tensor:
    """
    Pérdida skill alineada con Kaggle que desacopla h == 0 (peso w00z=1/8 exacto Kaggle)
    de h != 0 (peso 1-w00z=7/8 spin-up 01Z..23Z), evitando que 00Z y 01Z..23Z se contaminen.
    """
    # y_pred, yb: (B, T, 70, 35, 4); wb, hb: (B, T)
    err_sq = ((y_pred - yb) ** 2).mean(dim=(2, 3))  # (B, T, 4)
    m0 = hb == 0
    m1 = ~m0

    loss_parts = []
    if bool(m1.any()):
        w1 = wb[m1]
        mse1 = (err_sq[m1] * w1[:, None]).sum(dim=0) / (w1.sum() + 1e-8)
        loss1 = (torch.sqrt(mse1 + 1e-6) / clim_rmse_trn_t).mean()
        loss_parts.append((1.0 - w00z if bool(m0.any()) else 1.0) * loss1)
    if bool(m0.any()):
        w0 = wb[m0]
        mse0 = (err_sq[m0] * w0[:, None]).sum(dim=0) / (w0.sum() + 1e-8)
        loss0 = (torch.sqrt(mse0 + 1e-6) / clim_rmse_trn_t).mean()
        loss_parts.append((w00z if bool(m1.any()) else 1.0) * loss0)
    return sum(loss_parts)


def train_daily_member(
    name: str,
    model: torch.nn.Module,
    trn_mask: np.ndarray,
    val_mask: np.ndarray,
    times: np.ndarray,
    Wn: np.ndarray,
    Mn: np.ndarray,
    Sn: np.ndarray,
    Gn: np.ndarray,
    Tn: np.ndarray,
    h_tr: np.ndarray,
    Ytr: np.ndarray,
    sample_weights: np.ndarray,
    clim_rmse_trn_t: torch.Tensor,
    clim_rmse_val: np.ndarray,
    device: str,
    epochs: int = 24,
    accum_days: int = 1,
    lr: float = 1.5e-3,
    weight_decay: float = 1.5e-2,
    noise_std: float = 0.04,
    mixup_alpha: float = 0.0,
    mixup_p: float = 0.5,
    w00z: float = 0.125,
    seed: int = 42,
    select_on_val: bool = True,
    stop_epoch: int = 0,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, float, int, Dict, Dict]:
    seed_everything(seed)
    model = model.to(device)

    runs = build_daily_train_runs(times, trn_mask)
    rng = np.random.default_rng(seed)

    # Warm-start del sesgo estático 00Z estrictamente con muestras 00Z de train (cero fuga)
    # ANTES de clonar ema_model para que EMA arranque con el mismo sesgo exacto.
    m0_trn = np.where(trn_mask & (h_tr == 0))[0]
    if len(m0_trn) > 0 and hasattr(model, "branch_00z"):
        model.branch_00z.init_bias_from_train(
            torch.tensor(Wn[m0_trn, 4], dtype=torch.float32),
            torch.tensor(Ytr[m0_trn], dtype=torch.float32),
        )
    ema_model = copy.deepcopy(model).eval()

    # Separar grupos de parámetros: bias_00z sin weight_decay para no encoger el offset altitudinal
    p00z_bias = [p for n, p in model.named_parameters() if n == "branch_00z.bias_00z_norm" and p.requires_grad]
    p00z_net = [p for n, p in model.named_parameters() if n.startswith("branch_00z.") and n != "branch_00z.bias_00z_norm" and p.requires_grad]
    pmain = [p for n, p in model.named_parameters() if not n.startswith("branch_00z.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": pmain, "lr": lr, "weight_decay": weight_decay},
            {"params": p00z_net, "lr": lr * 1.5, "weight_decay": weight_decay * 2.0},
            {"params": p00z_bias, "lr": lr * 0.5, "weight_decay": 0.0},
        ]
    )

    steps_per_ep = max(1, int(np.ceil(len(runs) / max(1, accum_days))))
    total_steps = epochs * steps_per_ep
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[lr, lr * 1.5, lr * 0.5], total_steps=total_steps, pct_start=0.15
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_p00z = sum(p.numel() for p in p00z_net) + sum(p.numel() for p in p00z_bias)
    print(
        f"\n[{name}] Parámetros: {n_params:,} (branch_00z={n_p00z:,}) | "
        f"n_days={len(runs)} accum={accum_days} ({steps_per_ep} pasos/ep) | lr={lr} | seed={seed}"
    )

    val_idx = np.where(val_mask)[0]
    t_val = times[val_idx]
    best_sc, best_state, best_src, best_ep = -1e9, None, "LIVE", 1
    best_skill_d, best_rmse_d = {}, {}
    t_start = time.time()
    ema_decay = 0.992 if accum_days == 1 else 0.985

    # Índice de días completos de 24 h para Same-Day MixUp (mismas horas 00..23)
    full24_runs = [r for r in runs if len(r) == 24]

    n_run = min(epochs, stop_epoch) if stop_epoch and stop_epoch > 0 else epochs
    step_count = 0
    for ep in range(n_run):
        model.train()
        order = rng.permutation(len(runs))
        running_loss, n_steps = 0.0, 0
        optimizer.zero_grad()

        for pos_i, r_idx in enumerate(order):
            run = runs[int(r_idx)]
            xb = torch.tensor(Wn[run][None], dtype=torch.float32, device=device)
            mb = torch.tensor(Mn[run][None], dtype=torch.float32, device=device)
            sb = torch.tensor(Sn[run][None], dtype=torch.float32, device=device)
            gb = torch.tensor(Gn[run][None], dtype=torch.float32, device=device)
            tb = torch.tensor(Tn[run][None], dtype=torch.float32, device=device)
            hb = torch.tensor(h_tr[run][None], dtype=torch.long, device=device)
            wb = torch.tensor(sample_weights[run][None], dtype=torch.float32, device=device)
            yb = torch.tensor(Ytr[run][None], dtype=torch.float32, device=device)

            if mixup_alpha > 0.0 and len(run) == 24 and len(full24_runs) > 1 and rng.random() < mixup_p:
                r2 = full24_runs[int(rng.integers(0, len(full24_runs)))]
                if np.array_equal(h_tr[run], h_tr[r2]):
                    lam = float(rng.beta(mixup_alpha, mixup_alpha))
                    xb = lam * xb + (1.0 - lam) * torch.tensor(Wn[r2][None], dtype=torch.float32, device=device)
                    mb = lam * mb + (1.0 - lam) * torch.tensor(Mn[r2][None], dtype=torch.float32, device=device)
                    sb = lam * sb + (1.0 - lam) * torch.tensor(Sn[r2][None], dtype=torch.float32, device=device)
                    gb = lam * gb + (1.0 - lam) * torch.tensor(Gn[r2][None], dtype=torch.float32, device=device)
                    tb = lam * tb + (1.0 - lam) * torch.tensor(Tn[r2][None], dtype=torch.float32, device=device)
                    yb = lam * yb + (1.0 - lam) * torch.tensor(Ytr[r2][None], dtype=torch.float32, device=device)
                    wb = lam * wb + (1.0 - lam) * torch.tensor(sample_weights[r2][None], dtype=torch.float32, device=device)

            if noise_std > 0:
                xb = xb + torch.randn_like(xb) * noise_std
                mb = mb + torch.randn_like(mb) * (noise_std * 0.5)

            y_pred = model(xb, mb, sb, gb, tb, hb)
            loss = _compute_daily_loss(y_pred, yb, wb, hb, clim_rmse_trn_t, w00z=w00z)
            is_last = pos_i == len(order) - 1
            acc_div = accum_days if (not is_last or (pos_i + 1) % accum_days == 0) else ((pos_i + 1) % accum_days)
            (loss / acc_div).backward()
            running_loss += float(loss.item())

            if (pos_i + 1) % accum_days == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()
                step_count += 1
                if step_count < total_steps:
                    scheduler.step()
                update_ema(ema_model, model, decay=ema_decay)
                n_steps += 1

        # Evaluar en las horas Kaggle de val (idéntico al objetivo final)
        vp_live = predict_daily_seq_v8(
            model, Wn[val_idx], Mn[val_idx], Sn[val_idx], Gn[val_idx], Tn[val_idx], h_tr[val_idx], t_val, device
        )
        sc_live, rmse_live, skill_live = evaluate_skill_score(vp_live, Ytr[val_idx], clim_rmse_val)
        sc_ema, rmse_ema, skill_ema = -1e9, {}, {}
        if ep >= 5:
            vp_ema = predict_daily_seq_v8(
                ema_model, Wn[val_idx], Mn[val_idx], Sn[val_idx], Gn[val_idx], Tn[val_idx], h_tr[val_idx], t_val, device
            )
            sc_ema, rmse_ema, skill_ema = evaluate_skill_score(vp_ema, Ytr[val_idx], clim_rmse_val)

        if sc_ema >= sc_live:
            sc_ep, rmse_ep, skill_ep, src_ep, cand = sc_ema, rmse_ema, skill_ema, "EMA", ema_model
        else:
            sc_ep, rmse_ep, skill_ep, src_ep, cand = sc_live, rmse_live, skill_live, "LIVE", model

        mark = ""
        if not select_on_val:
            cand = ema_model if ep >= 5 else model
            src_ep = "EMA" if ep >= 5 else "LIVE"
            sc_ep, rmse_ep, skill_ep = (sc_ema, rmse_ema, skill_ema) if ep >= 5 else (sc_live, rmse_live, skill_live)
            best_sc, best_src, best_ep, best_rmse_d, best_skill_d = sc_ep, src_ep, ep + 1, rmse_ep, skill_ep
            best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
        elif sc_ep > best_sc:
            best_sc, best_src, best_ep, best_rmse_d, best_skill_d = sc_ep, src_ep, ep + 1, rmse_ep, skill_ep
            best_state = {k: v.detach().cpu().clone() for k, v in cand.state_dict().items()}
            mark = f" ★ BEST ({src_ep})"

        if (ep + 1) % 4 == 0 or mark:
            print(
                f"  Época {ep+1:02d}/{epochs} · loss {running_loss/max(len(order),1):.4f} · "
                f"Live {sc_live:.4f} | EMA {max(sc_ema, 0):.4f} · {skill_ep}{mark}"
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_oof = predict_daily_seq_v8(
        model, Wn[val_idx], Mn[val_idx], Sn[val_idx], Gn[val_idx], Tn[val_idx], h_tr[val_idx], t_val, device
    )
    sc_fin, rmse_fin, skill_fin = evaluate_skill_score(val_oof, Ytr[val_idx], clim_rmse_val)
    print(f"--> {name} listo en {time.time()-t_start:.1f}s | Best Ep={best_ep} ({best_src}) | Skill={sc_fin:.4f} | {skill_fin}")

    del model, ema_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return best_state, val_oof, sc_fin, best_ep, skill_fin, rmse_fin


def _resolve_daily_hp(args) -> Dict:
    dflt = DAILY_DEFAULTS[args.model]
    seed = dflt["seed"] if args.seed is None else args.seed
    w = args.width or dflt["w"]
    dropout = dflt["dropout"] if args.dropout is None else args.dropout
    lr = args.lr or dflt["lr"]
    wd = args.wd or dflt["wd"]
    noise = dflt["noise"] if args.noise_std is None else args.noise_std
    member = (
        args.model
        + (f"-{args.tag}" if args.tag else "")
        + ("" if args.lags == "default" else f"-lag{args.lags}")
        + ("-aa" if args.adaptive_anchor else "")
        + ("-mx" if args.mixup_alpha > 0 else "")
    )
    return dict(
        seed=seed, w=w, dropout=dropout, lr=lr, wd=wd, noise=noise,
        month_map=parse_recency(args.recency_weights),
        adaptive_anchor=bool(args.adaptive_anchor),
        mixup_alpha=float(args.mixup_alpha), mixup_p=float(args.mixup_p),
        member=member,
    )


def run(args) -> Dict:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    hp = _resolve_daily_hp(args)
    seed, member = hp["seed"], hp["member"]
    out_dir = Path(args.out_dir)
    oof_dir = out_dir / "oof"
    registro_path = Path(args.registro) if args.registro else out_dir / "registro.csv"
    folds = [int(k) for k in args.folds.split(",")]

    print(
        f"[run_cv_daily] {member} seed={seed} | device={device} | folds={folds} | epochs={args.epochs} | "
        f"w={hp['w']} do={hp['dropout']} lr={hp['lr']} wd={hp['wd']} accum={args.accum_days} "
        f"aa={hp['adaptive_anchor']} mx={hp['mixup_alpha']}"
    )

    Xtr, Ytr, ttr, st, _, _ = load_data(args)
    dem = st["dem"].astype(np.float32)
    dem_delta_km_t = torch.tensor(((dem - smooth_2d(dem, k=9)) / 1000.0).astype(np.float32), device=device)

    fold_res = {}
    for k in folds:
        t0 = time.time()
        trn_mask, val_mask = fold_masks(ttr, k)
        if args.smoke:
            idx_tr = np.where(trn_mask)[0]
            trn_mask = np.zeros_like(trn_mask)
            trn_mask[idx_tr[-min(len(idx_tr), args.max_train or 96) :]] = True
            idx_va = np.where(val_mask)[0]
            val_mask = np.zeros_like(val_mask)
            val_mask[idx_va[: min(len(idx_va), args.max_val or 48)]] = True

        d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, val_mask, device, lag_set=args.lags)
        sw = recency_sample_weights(ttr, trn_mask, hp["month_map"])

        seed_everything(seed)
        cls = DAILY_SEQ_CLASSES[args.model]
        model = cls(
            d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
            d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
            w=hp["w"], dropout=hp["dropout"], adaptive_anchor=hp["adaptive_anchor"],
        )
        _, oof, _, best_ep, _, _ = train_daily_member(
            f"{member} s{seed} fold{k}", model, trn_mask, val_mask, ttr,
            d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
            sw, d["clim_rmse_trn_t"], d["clim_rmse_val"], device,
            epochs=args.epochs, accum_days=args.accum_days, lr=hp["lr"], weight_decay=hp["wd"],
            noise_std=hp["noise"], mixup_alpha=hp["mixup_alpha"], mixup_p=hp["mixup_p"],
            w00z=args.w00z, seed=seed, select_on_val=not args.no_val_selection, stop_epoch=args.stop_epoch,
        )
        assert not np.isnan(oof).any(), f"NaN en OOF {member} fold{k}"
        p = save_oof(oof, ttr[val_mask], member, seed, k, oof_dir)
        res = kaggle_like_score(oof, Ytr[val_mask], ttr[val_mask], Ytr[trn_mask], ttr[trn_mask])
        res.update(best_ep=int(best_ep), n_train=int(trn_mask.sum()), n_val=int(val_mask.sum()), secs=round(time.time() - t0, 1), oof=str(p))
        fold_res[k] = res
        print(f"[run_cv_daily] fold{k}: {format_score(res)} | best_ep={best_ep} | {res['secs']}s -> {p}")
        del d, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cv_media = cv_media_ponderada({k: r["score"] for k, r in fold_res.items()})
    skill_media = {v: cv_media_ponderada({k: r["skill"][v] for k, r in fold_res.items()}) for v in VARS}
    print(f"[run_cv_daily] {member} s{seed}: cv_media ponderada={cv_media:.4f} | " + " ".join(f"{v}={s:.4f}" for v, s in skill_media.items()))

    summary = {
        "member": member, "seed": seed, "model": args.model, "epochs": args.epochs,
        "accum_days": args.accum_days, "w00z": args.w00z,
        "adaptive_anchor": hp["adaptive_anchor"], "mixup_alpha": hp["mixup_alpha"],
        "folds": {str(k): r for k, r in fold_res.items()}, "cv_media": cv_media, "skill_media": skill_media,
        "fold_weights": FOLD_WEIGHTS, "smoke": bool(args.smoke),
    }
    oof_dir.mkdir(parents=True, exist_ok=True)
    with open(oof_dir / f"oof_{member}_{seed}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if not args.no_registro:
        append_registro({
            "id_exp": args.id_exp or f"cv_{member}_s{seed}" + ("_SMOKE" if args.smoke else ""),
            "descripcion": args.descripcion or (
                f"CV {member} s{seed} ep{args.epochs} w{hp['w']} do{hp['dropout']} lr{hp['lr']} "
                f"wd{hp['wd']} accum={args.accum_days} w00z={args.w00z} aa={hp['adaptive_anchor']} mx={hp['mixup_alpha']}"
            ),
            "cv_fold1": fold_res.get(1, {}).get("score"),
            "cv_fold2": fold_res.get(2, {}).get("score"),
            "cv_fold3": fold_res.get(3, {}).get("score"),
            "cv_media": cv_media,
            **{f"skill_{v}": skill_media[v] for v in VARS},
            "commit": git_commit_short(),
        }, registro_path)
    return summary


def run_refit(args) -> Dict:
    from check_submission import build_submission, check_submission_df

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    hp = _resolve_daily_hp(args)
    seed, member = hp["seed"], hp["member"]
    out_dir = Path(args.out_dir)
    refit_dir = out_dir / "refit"
    refit_dir.mkdir(parents=True, exist_ok=True)
    registro_path = Path(args.registro) if args.registro else out_dir / "registro.csv"

    Xtr, Ytr, ttr, st, Xte, tte = load_data(args, need_test=True)
    trn_mask = np.ones(len(ttr), dtype=bool)
    log_mask = ttr >= get_fold(3).val_start
    if args.smoke:
        trn_mask = np.zeros(len(ttr), dtype=bool)
        trn_mask[-min(len(ttr), args.max_train or 96) :] = True
        log_mask = np.zeros(len(ttr), dtype=bool)
        log_mask[-min(len(ttr), args.max_val or 48) :] = True

    dem = st["dem"].astype(np.float32)
    dem_delta_km_t = torch.tensor(((dem - smooth_2d(dem, k=9)) / 1000.0).astype(np.float32), device=device)
    d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, log_mask, device, lag_set=args.lags)
    sw = recency_sample_weights(ttr, trn_mask, hp["month_map"])

    seed_everything(seed)
    cls = DAILY_SEQ_CLASSES[args.model]
    model = cls(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
        w=hp["w"], dropout=hp["dropout"], adaptive_anchor=hp["adaptive_anchor"],
    )
    t0 = time.time()
    state, _, _, _, _, _ = train_daily_member(
        f"REFIT {member} s{seed}", model, trn_mask, log_mask, ttr,
        d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
        sw, d["clim_rmse_trn_t"], d["clim_rmse_val"], device,
        epochs=args.epochs, accum_days=args.accum_days, lr=hp["lr"], weight_decay=hp["wd"],
        noise_std=hp["noise"], mixup_alpha=hp["mixup_alpha"], mixup_p=hp["mixup_p"],
        w00z=args.w00z, seed=seed, select_on_val=False, stop_epoch=args.stop_epoch,
    )

    model = cls(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
        w=hp["w"], dropout=0.0, adaptive_anchor=hp["adaptive_anchor"],
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in state.items()})

    W, M24, S24, GRAD, TD = build_v7_temporal_and_spatial_features(Xte, tte, lag_set=args.lags)
    pred = predict_daily_seq_v8(
        model,
        ((W - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        ((M24 - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        (S24 / d["sd_x"]).astype(np.float32),
        ((GRAD - d["mu_grad"]) / d["sd_grad"]).astype(np.float32),
        ((TD - d["mu_td"]) / d["sd_td"]).astype(np.float32),
        np.array([int(t[-2:]) for t in tte], dtype=np.int64), tte, device,
    )
    assert not np.isnan(pred).any(), "NaN en predicción de test"

    p_pred = save_pred_test(pred, tte, member, seed, refit_dir)
    p_model = refit_dir / f"model_{member}_{seed}.pt"
    torch.save({k: v.detach().cpu() for k, v in state.items()}, p_model)
    np.savez_compressed(
        refit_dir / f"norm_{member}_{seed}.npz",
        mu_x=d["mu_x"], sd_x=d["sd_x"], mu_td=np.array(d["mu_td"], np.float32), sd_td=np.array(d["sd_td"], np.float32),
        mu_grad=d["mu_grad"], sd_grad=d["sd_grad"], clim_trn=d["clim_trn"], anom_sd=d["anom_sd"],
        arch=np.array(args.model), width=np.array(hp["w"]), epochs=np.array(args.epochs),
        fno_modes=np.array((12, 8)),
        lag_set=np.array(args.lags), lags=np.array(LAG_SETS[args.lags]["lags"]),
        lag_window=np.array(LAG_SETS[args.lags]["window"]), lag_causal=np.array(LAG_SETS[args.lags]["causal"]),
        topo_extra=np.array(False), wind_head=np.array(False),
        adaptive_anchor=np.array(hp["adaptive_anchor"]),
    )
    print(f"[refit_daily] listo en {time.time() - t0:.1f}s -> {p_pred}, {p_model}")

    sub_name = ""
    sample_path = data_file("sample_submission.csv", args.data_dir)
    if not (args.smoke and not args.smoke_real) and sample_path.exists():
        sample = pd.read_csv(sample_path)
        sub = build_submission(pred, tte, sample)
        errors, warns = check_submission_df(sub, sample)
        if not errors:
            sub_dir = out_dir / "submissions"
            sub_dir.mkdir(parents=True, exist_ok=True)
            sub_name = f"sub_{datetime.now():%Y%m%d}_refit_{member}_{seed}.csv"
            sub.to_csv(sub_dir / sub_name, index=False)
            print(f"[refit_daily] submission válido -> {sub_dir / sub_name}")

    if not args.no_registro:
        append_registro({
            "id_exp": args.id_exp or f"refit_{member}_s{seed}" + ("_SMOKE" if args.smoke else ""),
            "descripcion": args.descripcion or f"REFIT 100% {member} s{seed} ep{args.epochs} stop{args.stop_epoch} accum={args.accum_days}",
            "archivo_submission": sub_name,
            "commit": git_commit_short(),
        }, registro_path)
    return {"pred_test": str(p_pred), "model": str(p_model), "submission": sub_name}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CV 3 folds / refit 100% para suite 2.5D Diaria [00Z..23Z] + ZeroZPhysBranch")
    p.add_argument("--model", choices=sorted(DAILY_DEFAULTS), required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--stop-epoch", type=int, default=0)
    p.add_argument("--folds", default="1,2,3")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--noise-std", type=float, default=None)
    p.add_argument("--accum-days", type=int, default=1)
    p.add_argument("--w00z", type=float, default=0.125)
    p.add_argument("--adaptive-anchor", action="store_true")
    p.add_argument("--mixup-alpha", type=float, default=0.0)
    p.add_argument("--mixup-p", type=float, default=0.5)
    p.add_argument("--recency-weights", default="v8")
    p.add_argument("--no-val-selection", action="store_true")
    p.add_argument("--lags", choices=sorted(LAG_SETS), default="default")
    p.add_argument("--tag", default="")
    p.add_argument("--id-exp", default=None)
    p.add_argument("--descripcion", default=None)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--registro", default=None)
    p.add_argument("--no-registro", action="store_true")
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--max-val", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-real", action="store_true")
    return p


def main(argv=None) -> Dict:
    args = build_parser().parse_args(argv)
    if args.smoke:
        args.epochs, args.cpu = 1, True
        args.max_train = args.max_train or 72
        args.max_val = args.max_val or 48
        if args.out_dir is None:
            args.out_dir = tempfile.mkdtemp(prefix="run_cv_daily_smoke_")
    if args.out_dir is None:
        args.out_dir = str(OUT_DIR)
    return run_refit(args) if args.refit else run(args)


if __name__ == "__main__":
    main()
