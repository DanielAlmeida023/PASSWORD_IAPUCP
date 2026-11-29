"""
EnsembleVN: ensamble de N miembros heterogéneos (varias semillas/arquitecturas/fno_modes) en UN nn.Module.

Generaliza train_v8.EnsembleV8 (4 miembros fijos) para el envío final (Fase 3/4 del plan):
  - `members` : nn.ModuleList, un DirectRes*V8 por miembro, construido con su propia config
                (arch, width, fno_modes) y dropout=0 (inferencia).
  - `blend_weights` : buffer (N, 4) [miembro, variable RH/T/U/V], columnas >= 0 que suman 1
                (mismo layout que blend.fit_blend y EnsembleV8.blend_weights).
  - forward: RH de CADA miembro se recorta a [0, 100] antes de mezclar, igual que predict_v7 hace con
    cada refit (pred_test_*.npy) y con cada OOF sobre el que blend.py ajusta los pesos. Así el modelo
    exportado reproduce exactamente blend(pred_test_*) (el recorte final de predict_v7 queda inocuo).

Normalización y lags COMPARTIDOS: todos los refits de run_cv.py --refit usan el 100 % del train, así que
prepare_split_tensors da las mismas stats (mu_x, sd_x, mu/sd_td, mu/sd_grad, anom_sd, clim) para todos;
`shared_norm_stats` lo verifica con assert y también que todos usen el mismo lag_set (las features de
entrada se construyen una sola vez para todo el ensamble).

La config de cada miembro se lee del norm_{miembro}_{seed}.npz del refit (arch, width, fno_modes,
lag_set). Se guarda como json en models/norm_stats.npz (`members_config`) para reconstruir el módulo
en la inferencia (app/inti_inference.py) sin depender de los archivos del refit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from daily_seq_model import DAILY_SEQ_CLASSES, predict_daily_seq_v8
from eof_mlp import SynopticEOFResMLP
from mos_ridge import ResidualDualSVDMOS
from seq_model import SEQ_CLASSES, predict_seq_v8
from train_v7 import FNOBlock2D, predict_v7
from zero_z import ZeroZStandaloneEnsemble
from train_v8 import (
    DirectResAxialNetV8,
    DirectResCNXUNetV8,
    DirectResConvNeXtV8,
    DirectResFNOV8,
    DirectResMultiScaleV8,
    DirectResUNetV8,
)

ARCH_CLASSES = {
    "convnext": DirectResConvNeXtV8,
    "multiscale": DirectResMultiScaleV8,
    "unet": DirectResUNetV8,
    "fno": DirectResFNOV8,
    "axial": DirectResAxialNetV8,
    "cnxunet": DirectResCNXUNetV8,
    "mos_ridge": ResidualDualSVDMOS,
    "eof_mlp": SynopticEOFResMLP,
    **SEQ_CLASSES,
    **DAILY_SEQ_CLASSES,
}
DEFAULT_FNO_MODES = (12, 8)  # el de DirectResFNOV8: capas (12,8),(12,8),(8,6)

# Claves de normalización que deben ser idénticas entre miembros (las guarda run_cv.run_refit)
SHARED_STAT_KEYS = ("mu_x", "sd_x", "mu_td", "sd_td", "mu_grad", "sd_grad", "anom_sd", "clim_trn")


def build_member_model(arch: str, grid, topo, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                       w: int, dropout: float, fno_modes: Optional[Sequence[int]] = None,
                       topo_extra: Optional[torch.Tensor] = None, wind_head: bool = False,
                       adaptive_anchor: bool = False, zero_z: bool = False,
                       bc_anchor: bool = False, hour_film: bool = False,
                       phys_extra: bool = False,
                       mos_rx: Optional[int] = None, mos_ry: Optional[int] = None,
                       eof_n_seeds: Optional[int] = None) -> nn.Module:
    """
    Construye un miembro DirectRes*V8 (única definición; run_cv.build_model la usa).
    topo_extra : None (default) o tensor (K, 70, 35) de topo_extra.build_topo_extra_features -> se concatena
                 detrás de los 10 canales topo (run_cv --topo-extra; cambia formas del state_dict).
    wind_head  : cabeza de viento DeepWindHead (run_cv --wind-head; cambia el state_dict).
    adaptive_anchor : ancla física con pesos de lag y escala GFS aprendibles (run_cv --adaptive-anchor).
    zero_z     : rama física dedicada 00Z ZeroZPhysBranch (run_cv / run_cv_seq --zero-z).
    bc_anchor  : ancla física Bias-Corrected GFS por hora UTC (run_cv / run_cv_seq --bc-anchor).
    hour_film  : modulación afín FiLM condicionada por hora UTC (run_cv / run_cv_seq --hour-film).
    """
    if arch not in ARCH_CLASSES:
        raise ValueError(f"arquitectura desconocida {arch!r}; opciones {sorted(ARCH_CLASSES)}")
    if arch == "mos_ridge":
        return ResidualDualSVDMOS(
            grid, topo, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            rx=int(mos_rx or w), ry=int(mos_ry or 128),
        )
    if arch == "eof_mlp":
        return SynopticEOFResMLP(
            grid, topo, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            w=w, dropout=dropout, rx=int(mos_rx or 256), ry=int(mos_ry or 128), n_seeds=int(eof_n_seeds or 3),
        )
    if topo_extra is not None:
        topo = torch.cat([topo, topo_extra.to(device=topo.device, dtype=topo.dtype)], dim=0)
    kw = {}
    if wind_head:
        kw["wind_head"] = True
    if adaptive_anchor:
        kw["adaptive_anchor"] = True
    if zero_z and arch not in DAILY_SEQ_CLASSES:
        kw["zero_z"] = True
    if bc_anchor and arch not in DAILY_SEQ_CLASSES:
        kw["bc_anchor"] = True
    if hour_film and arch not in DAILY_SEQ_CLASSES:
        kw["hour_film"] = True
    if phys_extra and arch not in DAILY_SEQ_CLASSES:
        kw["phys_extra"] = True
    model = ARCH_CLASSES[arch](grid, topo, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd, w=w, dropout=dropout, **kw)
    if arch == "fno" and fno_modes is not None:
        m1, m2 = (int(x) for x in fno_modes)
        # capas 1-2 con (m1, m2); capa 3 con (min(8,m1), min(6,m2)) como el original (12,8),(12,8),(8,6).
        # Cambia las formas del state_dict -> el ensamble debe construirse con los mismos modes.
        model.fno_layers = nn.Sequential(
            FNOBlock2D(w, m1, m2, dropout),
            FNOBlock2D(w, m1, m2, dropout),
            FNOBlock2D(w, min(8, m1), min(6, m2), dropout),
        )
    return model


def _scalar(z, key, default=None):
    if key not in z:
        return default
    v = np.asarray(z[key])
    return v.item() if v.ndim == 0 else v.tolist()


def member_config_from_norm(norm: Dict[str, np.ndarray], name: str) -> Dict:
    """Config de inferencia de un miembro a partir de su norm_{miembro}_{seed}.npz."""
    arch = str(np.asarray(norm["arch"]))
    member, seed = name.rsplit("_", 1)
    fno_modes = [int(x) for x in np.asarray(norm["fno_modes"]).tolist()] if arch == "fno" and "fno_modes" in norm else None
    return {
        "name": name,
        "member": member,
        "seed": int(seed),
        "arch": arch,
        "width": int(np.asarray(norm["width"])),
        "fno_modes": fno_modes,
        "lag_set": str(np.asarray(norm["lag_set"])) if "lag_set" in norm else "default",
        "epochs": _scalar(norm, "epochs"),
        # opciones de arquitectura (Fase 2.5); ausentes en refits antiguos => False
        "topo_extra": bool(_scalar(norm, "topo_extra", False)),
        "wind_head": bool(_scalar(norm, "wind_head", False)),
        "adaptive_anchor": bool(_scalar(norm, "adaptive_anchor", False)),
        "bc_anchor": bool(_scalar(norm, "bc_anchor", False)),
        "hour_film": bool(_scalar(norm, "hour_film", False)),
        "phys_extra": bool(_scalar(norm, "phys_extra", False)),
        "zero_z": bool(_scalar(norm, "zero_z", False)),
        **({"seq_len": int(_scalar(norm, "seq_len", 16))} if arch in SEQ_CLASSES else {}),
        **({"mos_rx": int(_scalar(norm, "mos_rx", 256)), "mos_ry": int(_scalar(norm, "mos_ry", 128))} if arch in ("mos_ridge", "eof_mlp") else {}),
        **({"eof_n_seeds": int(_scalar(norm, "eof_n_seeds", 3))} if arch == "eof_mlp" else {}),
    }


def shared_norm_stats(norms: Sequence[Dict[str, np.ndarray]], names: Sequence[str], rtol: float = 1e-5, atol: float = 1e-6) -> Dict[str, np.ndarray]:
    """
    Verifica (assert) que todos los miembros tienen las mismas stats de normalización y el mismo lag_set,
    y devuelve las del primero. Con refits al 100 % del train las stats son bit a bit iguales; la
    tolerancia solo absorbe diferencias de reducción entre máquinas (Kaggle vs local).
    """
    ref = norms[0]
    lag0 = str(np.asarray(ref["lag_set"])) if "lag_set" in ref else "default"
    for nm, z in zip(names[1:], norms[1:]):
        lag = str(np.asarray(z["lag_set"])) if "lag_set" in z else "default"
        assert lag == lag0, f"lag_set distinto: {names[0]}={lag0!r} vs {nm}={lag!r} (el ensamble comparte features)"
        for k in SHARED_STAT_KEYS:
            a, b = np.asarray(ref[k], np.float64), np.asarray(z[k], np.float64)
            assert a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol), (
                f"stats '{k}' distintas entre {names[0]} y {nm} (max|diff|="
                f"{np.abs(a - b).max() if a.shape == b.shape else 'shape'}): ¿algún refit no usó el 100 % del train "
                f"(--max-train/--smoke con otra semilla)? Una sola normalización compartida exige stats idénticas."
            )
    out = {k: np.asarray(ref[k]) for k in SHARED_STAT_KEYS}
    out["lag_set"] = np.array(lag0)
    return out


def normalize_features(W, M24, S24, GRAD, TD, stats) -> Dict[str, np.ndarray]:
    """Normalización de `train_v7.prepare_split_tensors` con stats guardadas (= run_cv.run_refit en test)."""
    mu_x, sd_x = stats["mu_x"], stats["sd_x"]
    mu_grad, sd_grad = stats["mu_grad"], stats["sd_grad"]
    mu_td, sd_td = float(stats["mu_td"]), float(stats["sd_td"])
    return {
        "Wn": ((W - mu_x) / sd_x).astype(np.float32),
        "Mn": ((M24 - mu_x) / sd_x).astype(np.float32),
        "Sn": (S24 / sd_x).astype(np.float32),
        "Gn": ((GRAD - mu_grad) / sd_grad).astype(np.float32),
        "Tn": ((TD - mu_td) / sd_td).astype(np.float32),
    }


def build_context(static: Dict[str, np.ndarray], stats: Dict[str, np.ndarray], device: str = "cpu") -> Dict[str, torch.Tensor]:
    """Tensores compartidos (grid, topo, lapse, dem_delta, mu/sd/anom_sd) igual que prepare_split_tensors."""
    from train import build_sampling_grid, build_topographic_features, smooth_2d

    dem = static["dem"].astype(np.float32)
    dem_smooth = smooth_2d(dem, k=9)
    lapse_phys = (-0.0065 * (dem - dem_smooth)).astype(np.float32)
    sd_x = np.asarray(stats["sd_x"], np.float32)
    from topo_extra import build_topo_extra_features

    topo_extra, _ = build_topo_extra_features(dem, static["wrf_lats"], static["wrf_lons"])
    return {
        "grid": build_sampling_grid(static, device),
        "topo": torch.tensor(build_topographic_features(dem, static["wrf_lats"], static["wrf_lons"]), dtype=torch.float32, device=device),
        "lapse_delta_norm": torch.tensor(lapse_phys / float(sd_x[1]), dtype=torch.float32, device=device),
        "dem_delta_km": torch.tensor(((dem - dem_smooth) / 1000.0).astype(np.float32), device=device),
        "topo_extra": torch.tensor(topo_extra, dtype=torch.float32, device=device),
        "mu_x": torch.tensor(np.asarray(stats["mu_x"], np.float32), device=device),
        "sd_x": torch.tensor(sd_x, device=device),
        "anom_sd": torch.tensor(np.asarray(stats["anom_sd"], np.float32), device=device),
    }


def _member_topo_extra(cfg: Dict, topo_extra: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if not cfg.get("topo_extra", False):
        return None
    if topo_extra is None:
        raise ValueError(f"el miembro {cfg.get('name')} usa topo_extra pero no se pasó el tensor (build_context lo da)")
    return topo_extra


class EnsembleVN(nn.Module):
    """N miembros DirectRes heterogéneos + pesos de mezcla por variable (N, 4), salida física (B, 70, 35, 4)."""

    def __init__(self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                 members_config: List[Dict], blend_weights: np.ndarray, topo_extra: Optional[torch.Tensor] = None,
                 zero_z_override_cfg: Optional[Dict] = None):
        super().__init__()
        bw = np.asarray(blend_weights, dtype=np.float32)
        n = len(members_config)
        assert n >= 1, "EnsembleVN necesita al menos 1 miembro"
        assert bw.shape == (n, 4), f"blend_weights {bw.shape} != ({n}, 4)"
        assert (bw >= -1e-6).all() and np.allclose(bw.sum(0), 1.0, atol=1e-4), f"blend_weights inválidos (col sums {bw.sum(0)})"
        self.members_config = [dict(c) for c in members_config]
        self.members = nn.ModuleList([
            build_member_model(c["arch"], grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                               w=int(c["width"]), dropout=0.0, fno_modes=c.get("fno_modes"),
                               topo_extra=_member_topo_extra(c, topo_extra), wind_head=bool(c.get("wind_head", False)),
                               adaptive_anchor=bool(c.get("adaptive_anchor", False)),
                               zero_z=bool(c.get("zero_z", False)),
                               bc_anchor=bool(c.get("bc_anchor", False)),
                               hour_film=bool(c.get("hour_film", False)),
                               phys_extra=bool(c.get("phys_extra", False)),
                               mos_rx=c.get("mos_rx"), mos_ry=c.get("mos_ry"),
                               eof_n_seeds=c.get("eof_n_seeds"))
            for c in members_config
        ])
        self.register_buffer("blend_weights", torch.tensor(bw, dtype=torch.float32))
        self.zero_z_override_cfg = dict(zero_z_override_cfg) if zero_z_override_cfg else None
        self.zero_z_alpha = float(zero_z_override_cfg.get("alpha", 1.0)) if zero_z_override_cfg else 0.0
        if zero_z_override_cfg:
            self.zero_z_override = ZeroZStandaloneEnsemble(
                grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                n_members=int(zero_z_override_cfg.get("n_members", 3)),
                w0=int(zero_z_override_cfg.get("w0", 24)),
                dropout=0.0,
                use_ridge=bool(zero_z_override_cfg.get("use_ridge", False)),
                ridge_rx=int(zero_z_override_cfg.get("ridge_rx", 80)),
                ridge_ry=int(zero_z_override_cfg.get("ridge_ry", 80)),
                ridge_weight=float(zero_z_override_cfg.get("ridge_weight", 0.65)),
            )
        else:
            self.zero_z_override = None

    def forward(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        out = None
        for i, m in enumerate(self.members):
            y = m(w_norm, m24_norm, s24_norm, grad_norm, td_norm, h)
            # recorte de RH por miembro (= predict_v7 en cada refit/OOF) antes de mezclar
            y = torch.cat([y[..., :1].clamp(0.0, 100.0), y[..., 1:]], dim=-1)
            term = self.blend_weights[i].view(1, 1, 1, 4) * y
            out = term if out is None else out + term
        if self.zero_z_override is not None:
            m0 = h == 0
            if bool(m0.any()):
                y0 = self.zero_z_override(w_norm[m0, 4], grad_norm[m0], td_norm[m0])
                out = out.clone()
                out[m0] = self.zero_z_alpha * y0 + (1.0 - self.zero_z_alpha) * out[m0]
        return out

    def has_sequence_members(self) -> bool:
        return any(getattr(m, "is_sequence_model", False) for m in self.members)

    def load_members(self, state_dicts: Sequence[Dict[str, torch.Tensor]]) -> None:
        """Carga estricta del state_dict de cada refit en su miembro."""
        assert len(state_dicts) == len(self.members)
        for c, m, sd in zip(self.members_config, self.members, state_dicts):
            dev = next(m.parameters()).device
            m.load_state_dict({k: v.float().to(dev) if v.is_floating_point() else v.to(dev) for k, v in sd.items()}, strict=True)

    def load_zero_z_override(self, state_dict: Dict[str, torch.Tensor]) -> None:
        assert self.zero_z_override is not None, "EnsembleVN no fue construido con zero_z_override_cfg"
        dev = next(self.zero_z_override.parameters()).device
        self.zero_z_override.load_state_dict(
            {k: v.float().to(dev) if v.is_floating_point() else v.to(dev) for k, v in state_dict.items()},
            strict=True,
        )


def build_ensemble_vn(static: Dict[str, np.ndarray], stats: Dict[str, np.ndarray], members_config: List[Dict],
                      blend_weights: np.ndarray, device: str = "cpu",
                      zero_z_override_cfg: Optional[Dict] = None) -> EnsembleVN:
    ctx = build_context(static, stats, device)
    return EnsembleVN(ctx["grid"], ctx["topo"], ctx["lapse_delta_norm"], ctx["dem_delta_km"], ctx["mu_x"], ctx["sd_x"],
                      ctx["anom_sd"], members_config, blend_weights, topo_extra=ctx["topo_extra"],
                      zero_z_override_cfg=zero_z_override_cfg).to(device)


def load_state_dict_float(path: Path, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """
    Lee models/modelo.pt. Si se exportó en float16 (archivo > 95 MB en float32), los tensores flotantes
    se pasan a float32 con .float() aquí; load_state_dict también castea, pero así es explícito.
    """
    sd = torch.load(path, map_location=device, weights_only=True)
    return {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}


def predict_ensemble_vn(
    model: EnsembleVN,
    Wn: np.ndarray,
    Mn: np.ndarray,
    Sn: np.ndarray,
    Gn: np.ndarray,
    Tn: np.ndarray,
    h_all: np.ndarray,
    times: Sequence[str],
    out_idx: Optional[Sequence[int]] = None,
    device: str = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """
    Predice con EnsembleVN soportando mezcla de miembros 2D (hora-a-hora) y 2.5D (`sequnet`).
    Los miembros `sequnet` corren por ventanas deslizantes sobre TODA la secuencia horaria `times`
    y luego se recortan a `out_idx`; los miembros 2D corren directamente sobre `out_idx`.
    """
    idx = np.arange(len(Wn), dtype=np.int64) if out_idx is None else np.asarray(out_idx, dtype=np.int64)
    if not model.has_sequence_members():
        return predict_v7(model, Wn[idx], Mn[idx], Sn[idx], Gn[idx], Tn[idx], h_all[idx], device, bs=batch_size)

    model.eval()
    bw = model.blend_weights.detach().cpu().numpy()  # (N, 4)
    acc = np.zeros((len(idx), 70, 35, 4), dtype=np.float64)
    for i, (cfg, m) in enumerate(zip(model.members_config, model.members)):
        if getattr(m, "is_daily_sequence", False):
            y_full = predict_daily_seq_v8(m, Wn, Mn, Sn, Gn, Tn, h_all, times, device)
            y_i = y_full[idx]
        elif getattr(m, "is_sequence_model", False):
            seq_len = int(cfg.get("seq_len", 16))
            y_full = predict_seq_v8(
                m, Wn, Mn, Sn, Gn, Tn, h_all, times, device,
                seq_len=seq_len, stride=max(1, seq_len // 4),
            )
            y_i = y_full[idx]
        else:
            y_i = predict_v7(m, Wn[idx], Mn[idx], Sn[idx], Gn[idx], Tn[idx], h_all[idx], device, bs=batch_size)
        y_i[..., 0] = np.clip(y_i[..., 0], 0.0, 100.0)
        acc += y_i.astype(np.float64) * bw[i][None, None, None, :]
    out = acc.astype(np.float32)
    if getattr(model, "zero_z_override", None) is not None:
        m0 = np.asarray(h_all)[idx] == 0
        if bool(m0.any()):
            idx0 = idx[m0]
            with torch.no_grad():
                y0_list = []
                for s in range(0, len(idx0), batch_size):
                    sl = idx0[s : s + batch_size]
                    y0 = model.zero_z_override(
                        torch.tensor(Wn[sl, 4], dtype=torch.float32, device=device),
                        torch.tensor(Gn[sl], dtype=torch.float32, device=device),
                        torch.tensor(Tn[sl], dtype=torch.float32, device=device),
                    ).cpu().numpy()
                    y0_list.append(y0)
                y0_all = np.concatenate(y0_list, axis=0).astype(np.float32)
            a = float(model.zero_z_alpha)
            out[m0] = a * y0_all + (1.0 - a) * out[m0]
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out


def load_ensemble_vn(models_dir: Path, static: Dict[str, np.ndarray], device: str = "cpu"):
    """(modelo en eval, stats) desde <models_dir>/modelo.pt + norm_stats.npz (arch='ensemble_vn')."""
    models_dir = Path(models_dir)
    stats = dict(np.load(models_dir / "norm_stats.npz"))
    arch = str(stats["arch"])
    assert arch == "ensemble_vn", f"norm_stats.npz declara arch={arch!r}, se esperaba 'ensemble_vn'"
    cfg = json.loads(str(stats["members_config"]))
    z0_cfg = json.loads(str(stats["zero_z_override_config"])) if "zero_z_override_config" in stats else None
    model = build_ensemble_vn(static, stats, cfg, stats["blend_weights"], device, zero_z_override_cfg=z0_cfg)
    model.load_state_dict(load_state_dict_float(models_dir / "modelo.pt", device), strict=True)
    model.eval()
    return model, stats
