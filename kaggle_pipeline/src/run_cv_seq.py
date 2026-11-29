"""
CV temporal de 3 folds y refit 100 % para la suite 2.5D Espaciotemporal por Ventanas Deslizantes
(`sequnet`, `seqcnx`, `seqaxial`, `seqfno`), con soporte opcional para `ZeroZPhysBranch` (`--zero-z`)
y `AdaptivePhysicalAnchor` (`--adaptive-anchor`).

Mantiene 100 % de compatibilidad con el ecosistema de `plan-ataque`:
  - Exactamente los mismos 3 folds rolling-origin con gap 24 h (`cv.py`) y métrica (`metrics.py`).
  - Ventanas de entrenamiento (T=16 h, batch_seqs=2) estrictamente dentro de tramos contiguos de `trn_mask`.
  - Evaluación sobre `val_mask` con `predict_seq_v8` (4x TTA por solape) EXCLUSIVAMENTE sobre `ttr[val_mask]`.
  - Con `--zero-z`: warm-start exacto de `branch_00z.bias_00z_norm` desde `trn_mask & (h == 0)` ANTES de
    clonar `ema_model`, pérdida desacoplada 00Z (peso 1/8 Kaggle) vs 01Z..23Z (7/8) y 3 grupos AdamW.
  - Guarda OOF estándar (`experiments/oof/`) compatible con `blend.py` y refits (`experiments/refit/`)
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
from metrics import VARS, format_score, kaggle_like_score  # noqa: E402
from oof_io import save_oof, save_pred_test  # noqa: E402
from paths import DATA_DIR, OUT_DIR, data_file  # noqa: E402
from registro import append_registro, git_commit_short  # noqa: E402
from run_cv import load_data, parse_recency, recency_sample_weights  # noqa: E402
from seed import seed_everything  # noqa: E402
from seq_model import SEQ_CLASSES, predict_seq_v8, split_contiguous_runs  # noqa: E402
from train import evaluate_skill_score, smooth_2d  # noqa: E402
from train_v3 import update_ema  # noqa: E402
from train_v7 import LAG_SETS, build_v7_temporal_and_spatial_features, prepare_split_tensors  # noqa: E402
from zero_z import compute_decoupled_skill_loss  # noqa: E402

SEQ_DEFAULTS: Dict[str, Dict] = {
    "sequnet": dict(w=64, dropout=0.14, lr=1.5e-3, wd=1.5e-2, noise=0.040, seed=42),
    "seqcnx": dict(w=64, dropout=0.14, lr=1.5e-3, wd=1.5e-2, noise=0.045, seed=42),
    "seqaxial": dict(w=64, dropout=0.14, lr=1.5e-3, wd=1.5e-2, noise=0.040, seed=42),
    "seqfno": dict(w=32, dropout=0.16, lr=1.8e-3, wd=2.0e-2, noise=0.045, seed=42),
}


def build_train_runs(times: np.ndarray, trn_mask: np.ndarray) -> List[np.ndarray]:
    """Listas de índices globales contiguos estrictamente dentro de `trn_mask`."""
    idx_trn = np.where(trn_mask)[0]
    if len(idx_trn) == 0:
        return []
    t_sub = np.asarray(times)[idx_trn].astype(str)
    hrs = pd.to_datetime(t_sub, format="%Y%m%d%H").values.astype("datetime64[h]").astype(np.int64)
    med_dt = int(np.median(np.diff(hrs))) if len(hrs) > 1 else 1
    max_gap = max(1, med_dt)
    local_runs = split_contiguous_runs(t_sub, max_gap_h=max_gap)
    return [idx_trn[r] for r in local_runs]


def sample_epoch_windows(
    runs: List[np.ndarray], seq_len: int, stride_trn: int, rng: np.random.Generator
) -> List[np.ndarray]:
    """Ventanas contiguas de largo `seq_len` con desplazamiento aleatorio por época."""
    windows: List[np.ndarray] = []
    for run in runs:
        L = len(run)
        if L < seq_len:
            continue
        max_off = min(stride_trn, max(1, L - seq_len + 1))
        offset = int(rng.integers(0, max_off))
        for st in range(offset, L - seq_len + 1, stride_trn):
            windows.append(run[st : st + seq_len])
        if (L - seq_len - offset) % stride_trn != 0 and L >= seq_len:
            windows.append(run[L - seq_len : L])
    if not windows:
        for run in runs:
            if len(run) >= 2:
                windows.append(run)
    rng.shuffle(windows)
    return windows


def train_seq_member(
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
    seq_len: int = 16,
    stride_trn: int = 8,
    batch_seqs: int = 2,
    lr: float = 1.5e-3,
    weight_decay: float = 1.5e-2,
    noise_std: float = 0.04,
    tdiff_w: float = 0.0,
    w00z: float = 0.125,
    seed: int = 42,
    select_on_val: bool = True,
    stop_epoch: int = 0,
    loss_weights=None,
    select_weights=None,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, float, int, Dict, Dict]:
    seed_everything(seed)
    model = model.to(device)
    lw_t = None
    if loss_weights is not None:
        lw_t = torch.tensor(np.asarray(loss_weights, dtype=np.float32), device=device)
        lw_t = lw_t / lw_t.sum()
    sw_sel = None
    if select_weights is not None:
        arr = np.asarray(select_weights, dtype=np.float64)
        sw_sel = arr / arr.sum()
    if bool(getattr(model, "bc_anchor", False)):
        itr0 = np.where(trn_mask)[0]
        model.anchor.init_from_train(
            torch.tensor(Wn[itr0, 4], dtype=torch.float32),
            torch.tensor(Ytr[itr0], dtype=torch.float32),
            torch.tensor(h_tr[itr0], dtype=torch.long),
            weights=torch.tensor(sample_weights[itr0], dtype=torch.float32),
        )
    use_zero_z = bool(getattr(model, "zero_z", False))

    # Warm-start exacto del sesgo 00Z estrictamente desde train ANTES de clonar EMA
    if use_zero_z:
        m0_trn = np.where(trn_mask & (h_tr == 0))[0]
        if len(m0_trn) > 0:
            model.branch_00z.init_bias_from_train(
                torch.tensor(Wn[m0_trn, 4], dtype=torch.float32),
                torch.tensor(Ytr[m0_trn], dtype=torch.float32),
            )
    ema_model = copy.deepcopy(model).eval()

    runs = build_train_runs(times, trn_mask)
    eff_seq = min(seq_len, max((len(r) for r in runs), default=1))
    rng = np.random.default_rng(seed)

    probe_wins = sample_epoch_windows(runs, eff_seq, stride_trn, np.random.default_rng(seed + 999))
    steps_per_ep = max(1, int(np.ceil(len(probe_wins) / batch_seqs)))
    total_steps = epochs * (steps_per_ep + 2)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n[{name}] Parámetros: {n_params:,} | zero_z={use_zero_z} | seq_len={eff_seq} stride_trn={stride_trn} "
        f"batch_seqs={batch_seqs} (~{steps_per_ep} pasos/ep) | lr={lr} | seed={seed}"
    )

    if use_zero_z:
        p00z_bias = [p for n, p in model.named_parameters() if n == "branch_00z.bias_00z_norm" and p.requires_grad]
        p00z_net = [p for n, p in model.named_parameters() if n.startswith("branch_00z.") and n != "branch_00z.bias_00z_norm" and p.requires_grad]
        pmain = [p for n, p in model.named_parameters() if not n.startswith("branch_00z.") and p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": pmain, "lr": lr, "weight_decay": weight_decay},
                {"params": p00z_net, "lr": lr * 2.0, "weight_decay": weight_decay * 2.0},
                {"params": p00z_bias, "lr": lr * 0.5, "weight_decay": 0.0},
            ]
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[lr, lr * 2.0, lr * 0.5], total_steps=total_steps, pct_start=0.15
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.15
        )

    val_idx = np.where(val_mask)[0]
    t_val = times[val_idx]
    best_sc, best_state, best_src, best_ep = -1e9, None, "LIVE", 1
    best_skill_d, best_rmse_d = {}, {}
    t_start = time.time()
    step_count = 0

    n_run = min(epochs, stop_epoch) if stop_epoch and stop_epoch > 0 else epochs
    for ep in range(n_run):
        model.train()
        wins = sample_epoch_windows(runs, eff_seq, stride_trn, rng)
        running_loss, n_batches = 0.0, 0

        for s in range(0, len(wins), batch_seqs):
            chunk = wins[s : s + batch_seqs]
            L0 = len(chunk[0])
            chunk = [w for w in chunk if len(w) == L0]
            b_idx = np.stack(chunk, axis=0)

            xb = torch.tensor(Wn[b_idx], dtype=torch.float32, device=device)
            mb = torch.tensor(Mn[b_idx], dtype=torch.float32, device=device)
            sb = torch.tensor(Sn[b_idx], dtype=torch.float32, device=device)
            gb = torch.tensor(Gn[b_idx], dtype=torch.float32, device=device)
            tb = torch.tensor(Tn[b_idx], dtype=torch.float32, device=device)
            hb = torch.tensor(h_tr[b_idx], dtype=torch.long, device=device)
            wb = torch.tensor(sample_weights[b_idx], dtype=torch.float32, device=device)
            yb = torch.tensor(Ytr[b_idx], dtype=torch.float32, device=device)

            if noise_std > 0:
                xb = xb + torch.randn_like(xb) * noise_std
                mb = mb + torch.randn_like(mb) * (noise_std * 0.5)

            y_pred = model(xb, mb, sb, gb, tb, hb)
            if use_zero_z:
                skill_loss = compute_decoupled_skill_loss(y_pred, yb, wb, hb, clim_rmse_trn_t, w00z=w00z, lw_t=lw_t)
            else:
                err_sq = ((y_pred - yb) ** 2).mean(dim=(2, 3))
                w_mse = (err_sq * wb[..., None]).sum(dim=(0, 1)) / (wb.sum() + 1e-8)
                st_t = torch.sqrt(w_mse + 1e-6) / clim_rmse_trn_t
                skill_loss = st_t.mean() if lw_t is None else (st_t * lw_t).sum()

            if tdiff_w > 0.0 and y_pred.shape[1] > 1:
                dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
                dy_true = yb[:, 1:] - yb[:, :-1]
                d_mse = ((dy_pred - dy_true) ** 2).mean(dim=(0, 1, 2, 3))
                dt_t = torch.sqrt(d_mse + 1e-6) / clim_rmse_trn_t
                skill_loss = skill_loss + tdiff_w * (dt_t.mean() if lw_t is None else (dt_t * lw_t).sum())

            optimizer.zero_grad()
            skill_loss.backward()
            if use_zero_z:
                torch.nn.utils.clip_grad_norm_(pmain, max_norm=2.0)
                torch.nn.utils.clip_grad_norm_(p00z_net + p00z_bias, max_norm=2.0)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            step_count += 1
            if step_count < total_steps:
                scheduler.step()
            update_ema(ema_model, model, decay=0.992)

            running_loss += float(skill_loss.item())
            n_batches += 1

        # En épocas tempranas (<7) usar stride rápido para monitoreo; desde ep>=7 usar stride completo (4x TTA)
        eval_stride = max(1, eff_seq // 4) if (ep >= 6 or ep == n_run - 1) else max(1, eff_seq // 2)
        if not select_on_val and ep < n_run - 1 and (ep + 1) % 4 != 0:
            # En refit sin selección por val no gastar tiempo evaluando cada época intermedia
            continue

        vp_live = predict_seq_v8(
            model, Wn[val_idx], Mn[val_idx], Sn[val_idx], Gn[val_idx], Tn[val_idx], h_tr[val_idx], t_val,
            device, seq_len=eff_seq, stride=eval_stride,
        )
        sc_live, rmse_live, skill_live = evaluate_skill_score(vp_live, Ytr[val_idx], clim_rmse_val)
        if sw_sel is not None:
            sc_live = float(sum(skill_live[v] * float(w) for v, w in zip(VARS, sw_sel)))
        sc_ema, rmse_ema, skill_ema = -1e9, {}, {}
        if ep >= 5:
            vp_ema = predict_seq_v8(
                ema_model, Wn[val_idx], Mn[val_idx], Sn[val_idx], Gn[val_idx], Tn[val_idx], h_tr[val_idx], t_val,
                device, seq_len=eff_seq, stride=eval_stride,
            )
            sc_ema, rmse_ema, skill_ema = evaluate_skill_score(vp_ema, Ytr[val_idx], clim_rmse_val)
            if sw_sel is not None:
                sc_ema = float(sum(skill_ema[v] * float(w) for v, w in zip(VARS, sw_sel)))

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
                f"  Época {ep+1:02d}/{epochs} · loss {running_loss/max(n_batches,1):.4f} · "
                f"Live {sc_live:.4f} | EMA {max(sc_ema, 0):.4f} · {skill_ep}{mark}"
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_oof = predict_seq_v8(
        model, Wn[val_idx], Mn[val_idx], Sn[val_idx], Gn[val_idx], Tn[val_idx], h_tr[val_idx], t_val,
        device, seq_len=eff_seq, stride=max(1, eff_seq // 4),
    )
    sc_fin, rmse_fin, skill_fin = evaluate_skill_score(val_oof, Ytr[val_idx], clim_rmse_val)
    print(f"--> {name} listo en {time.time()-t_start:.1f}s | Best Ep={best_ep} ({best_src}) | Skill={sc_fin:.4f} | {skill_fin}")

    del model, ema_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return best_state, val_oof, sc_fin, best_ep, skill_fin, rmse_fin


def _resolve_seq_hp(args) -> Dict:
    dflt = SEQ_DEFAULTS[args.model]
    seed = dflt["seed"] if args.seed is None else args.seed
    w = args.width or dflt["w"]
    dropout = dflt["dropout"] if args.dropout is None else args.dropout
    lr = args.lr or dflt["lr"]
    wd = args.wd or dflt["wd"]
    noise = dflt["noise"] if args.noise_std is None else args.noise_std
    var_focus = getattr(args, "var_focus", "all")
    if var_focus == "uv":
        loss_w = [0.0, 0.0, 0.5, 0.5]
        select_w = [0.0, 0.0, 0.5, 0.5]
    elif var_focus == "rht":
        loss_w = [0.5, 0.5, 0.0, 0.0]
        select_w = [0.5, 0.5, 0.0, 0.0]
    else:
        loss_w = None
        select_w = None
    member = (
        args.model
        + (f"-{args.tag}" if args.tag else "")
        + ("" if args.lags == "default" else f"-lag{args.lags}")
        + ("-aa" if args.adaptive_anchor else "")
        + ("-px" if args.phys_extra else "")
        + ("-bc" if args.bc_anchor else "")
        + ("-hf" if args.hour_film else "")
        + ("-z0" if args.zero_z else "")
        + ("" if var_focus == "all" else f"-{var_focus}")
    )
    return dict(
        seed=seed, w=w, dropout=dropout, lr=lr, wd=wd, noise=noise,
        month_map=parse_recency(args.recency_weights),
        adaptive_anchor=bool(args.adaptive_anchor),
        phys_extra=bool(args.phys_extra),
        bc_anchor=bool(args.bc_anchor),
        hour_film=bool(args.hour_film),
        zero_z=bool(args.zero_z),
        loss_w=loss_w,
        select_w=select_w,
        var_focus=var_focus,
        member=member,
    )


def run(args) -> Dict:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    hp = _resolve_seq_hp(args)
    seed, member = hp["seed"], hp["member"]
    out_dir = Path(args.out_dir)
    oof_dir = out_dir / "oof"
    registro_path = Path(args.registro) if args.registro else out_dir / "registro.csv"
    folds = [int(k) for k in args.folds.split(",")]

    print(
        f"[run_cv_seq] {member} seed={seed} | device={device} | folds={folds} | epochs={args.epochs} stop={args.stop_epoch} | "
        f"w={hp['w']} seq_len={args.seq_len} stride_trn={args.stride_trn} aa={hp['adaptive_anchor']} z0={hp['zero_z']}"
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
            val_mask[idx_va[: min(len(idx_va), args.max_val or 64)]] = True

        d = prepare_split_tensors(Xtr, Ytr, ttr, st, trn_mask, val_mask, device, lag_set=args.lags)
        sw = recency_sample_weights(ttr, trn_mask, hp["month_map"])

        seed_everything(seed)
        cls = SEQ_CLASSES[args.model]
        model = cls(
            d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
            d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
            w=hp["w"], dropout=hp["dropout"], adaptive_anchor=hp["adaptive_anchor"], zero_z=hp["zero_z"],
            bc_anchor=hp["bc_anchor"], hour_film=hp["hour_film"], phys_extra=hp["phys_extra"],
        )
        _, oof, _, best_ep, _, _ = train_seq_member(
            f"{member} s{seed} fold{k}", model, trn_mask, val_mask, ttr,
            d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
            sw, d["clim_rmse_trn_t"], d["clim_rmse_val"], device,
            epochs=args.epochs, seq_len=args.seq_len, stride_trn=args.stride_trn,
            batch_seqs=args.batch_seqs, lr=hp["lr"], weight_decay=hp["wd"],
            noise_std=hp["noise"], tdiff_w=args.tdiff_w, w00z=args.w00z, seed=seed,
            select_on_val=not args.no_val_selection, stop_epoch=args.stop_epoch,
            loss_weights=hp["loss_w"], select_weights=hp["select_w"],
        )
        assert not np.isnan(oof).any(), f"NaN en OOF {member} fold{k}"
        p = save_oof(oof, ttr[val_mask], member, seed, k, oof_dir)
        res = kaggle_like_score(oof, Ytr[val_mask], ttr[val_mask], Ytr[trn_mask], ttr[trn_mask])
        res.update(best_ep=int(best_ep), n_train=int(trn_mask.sum()), n_val=int(val_mask.sum()), secs=round(time.time() - t0, 1), oof=str(p))
        fold_res[k] = res
        print(f"[run_cv_seq] fold{k}: {format_score(res)} | best_ep={best_ep} | {res['secs']}s -> {p}")
        del d, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cv_media = cv_media_ponderada({k: r["score"] for k, r in fold_res.items()})
    skill_media = {v: cv_media_ponderada({k: r["skill"][v] for k, r in fold_res.items()}) for v in VARS}
    print(f"[run_cv_seq] {member} s{seed}: cv_media ponderada={cv_media:.4f} | " + " ".join(f"{v}={s:.4f}" for v, s in skill_media.items()))

    summary = {
        "member": member, "seed": seed, "model": args.model, "epochs": args.epochs,
        "seq_len": args.seq_len, "stride_trn": args.stride_trn,
        "adaptive_anchor": hp["adaptive_anchor"], "zero_z": hp["zero_z"], "tdiff_w": float(args.tdiff_w),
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
                f"CV {member} s{seed} ep{args.epochs} stop{args.stop_epoch} w{hp['w']} T{args.seq_len} st{args.stride_trn} "
                f"do{hp['dropout']} lr{hp['lr']} wd{hp['wd']} aa={hp['adaptive_anchor']} z0={hp['zero_z']}"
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
    hp = _resolve_seq_hp(args)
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
    cls = SEQ_CLASSES[args.model]
    model = cls(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
        w=hp["w"], dropout=hp["dropout"], adaptive_anchor=hp["adaptive_anchor"], zero_z=hp["zero_z"],
        bc_anchor=hp["bc_anchor"], hour_film=hp["hour_film"], phys_extra=hp["phys_extra"],
    )
    t0 = time.time()
    state, _, _, _, _, _ = train_seq_member(
        f"REFIT {member} s{seed}", model, trn_mask, log_mask, ttr,
        d["Wn"], d["Mn"], d["Sn"], d["Gn"], d["Tn"], d["h_tr"], Ytr,
        sw, d["clim_rmse_trn_t"], d["clim_rmse_val"], device,
        epochs=args.epochs, seq_len=args.seq_len, stride_trn=args.stride_trn,
        batch_seqs=args.batch_seqs, lr=hp["lr"], weight_decay=hp["wd"],
        noise_std=hp["noise"], tdiff_w=args.tdiff_w, w00z=args.w00z, seed=seed,
        select_on_val=False, stop_epoch=args.stop_epoch,
        loss_weights=hp["loss_w"], select_weights=hp["select_w"],
    )

    model = cls(
        d["grid_t"], d["topo_t"], d["lapse_delta_norm"], dem_delta_km_t,
        d["mu_x_t"], d["sd_x_t"], d["anom_sd_t"],
        w=hp["w"], dropout=0.0, adaptive_anchor=hp["adaptive_anchor"], zero_z=hp["zero_z"],
        bc_anchor=hp["bc_anchor"], hour_film=hp["hour_film"], phys_extra=hp["phys_extra"],
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in state.items()})

    W, M24, S24, GRAD, TD = build_v7_temporal_and_spatial_features(Xte, tte, lag_set=args.lags)
    pred = predict_seq_v8(
        model,
        ((W - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        ((M24 - d["mu_x"]) / d["sd_x"]).astype(np.float32),
        (S24 / d["sd_x"]).astype(np.float32),
        ((GRAD - d["mu_grad"]) / d["sd_grad"]).astype(np.float32),
        ((TD - d["mu_td"]) / d["sd_td"]).astype(np.float32),
        np.array([int(t[-2:]) for t in tte], dtype=np.int64), tte,
        device, seq_len=args.seq_len, stride=max(1, args.seq_len // 4),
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
        phys_extra=np.array(hp["phys_extra"]),
        bc_anchor=np.array(hp["bc_anchor"]),
        hour_film=np.array(hp["hour_film"]),
        zero_z=np.array(hp["zero_z"]),
        seq_len=np.array(int(args.seq_len)),
    )
    print(f"[refit_seq] listo en {time.time() - t0:.1f}s -> {p_pred}, {p_model}")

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
            print(f"[refit_seq] submission válido -> {sub_dir / sub_name}")

    if not args.no_registro:
        append_registro({
            "id_exp": args.id_exp or f"refit_{member}_s{seed}" + ("_SMOKE" if args.smoke else ""),
            "descripcion": args.descripcion or f"REFIT 100% {member} s{seed} ep{args.epochs} stop{args.stop_epoch} T{args.seq_len} z0={hp['zero_z']}",
            "archivo_submission": sub_name,
            "commit": git_commit_short(),
        }, registro_path)
    return {"pred_test": str(p_pred), "model": str(p_model), "submission": sub_name}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CV 3 folds / refit 100% para suite 2.5D por ventanas deslizantes")
    p.add_argument("--model", choices=sorted(SEQ_DEFAULTS), default="sequnet")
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
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--stride-trn", type=int, default=8)
    p.add_argument("--batch-seqs", type=int, default=2)
    p.add_argument("--tdiff-w", type=float, default=0.0)
    p.add_argument("--w00z", type=float, default=0.125)
    p.add_argument("--adaptive-anchor", action="store_true")
    p.add_argument("--phys-extra", action="store_true", help="+canales físicos reales [sufijo -px]")
    p.add_argument("--bc-anchor", action="store_true", help="ancla física Bias-Corrected GFS por hora UTC [sufijo -bc]")
    p.add_argument("--hour-film", action="store_true", help="modulación FiLM por hora UTC [sufijo -hf]")
    p.add_argument("--zero-z", action="store_true", help="activa rama física dedicada 00Z (ZeroZPhysBranch) [sufijo -z0]")
    p.add_argument("--var-focus", choices=("all", "uv", "rht"), default="all",
                   help="especialista por grupo de variables: all | uv | rht [sufijo -uv/-rht]")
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
        args.seq_len = min(args.seq_len, 8)
        args.stride_trn = min(args.stride_trn, 4)
        args.max_train = args.max_train or 64
        args.max_val = args.max_val or 32
        if args.out_dir is None:
            args.out_dir = tempfile.mkdtemp(prefix="run_cv_seq_smoke_")
    if args.out_dir is None:
        args.out_dir = str(OUT_DIR)
    return run_refit(args) if args.refit else run(args)


if __name__ == "__main__":
    main()
