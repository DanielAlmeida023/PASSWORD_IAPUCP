"""
Rama física dedicada para el régimen de inicialización 00Z (`wrfinput` desde GFS 00Z)
y función de pérdida desacoplada 00Z (peso 1/8 Kaggle) vs 01Z..23Z (peso 7/8).

Módulo independiente (solo depende de PyTorch) reutilizado por `train_v8.py`, `seq_model.py`
y `daily_seq_model.py`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroZPhysBranch(nn.Module):
    """
    Rama física dedicada para la hora de inicialización 00Z (wrfinput desde GFS 00Z).
    Usa EXCLUSIVAMENTE el instante t=00Z (cero lags t±1..±24), interpolación bilineal,
    mezcla lineal 4x4 inicializada en identidad, lapse-rate altitudinal, sesgo por píxel
    en unidades normalizadas (warm-start exacto desde train 00Z) y una mini-CNN residual
    fuertemente regularizada (~20k params).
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
        w0: int = 24,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.register_buffer("grid", grid)
        self.register_buffer("topo", topo_features[None])
        self.register_buffer("lapse_delta", lapse_delta_norm[None, None])
        self.register_buffer("dem_delta_km", dem_delta_km[None, :, :, None])
        self.register_buffer("mu_x", mu_x)
        self.register_buffer("sd_x", sd_x)
        self.register_buffer("anom_sd", anom_sd)

        self.delta_w = nn.Parameter(torch.zeros(4, 4))
        self.lapse_t = nn.Parameter(torch.tensor(-6.5))
        self.lapse_rh = nn.Parameter(torch.tensor(0.0))
        self.bias_00z_norm = nn.Parameter(torch.zeros(1, 70, 35, 4))

        in_ch = 4 + 6 + 1 + 1 + 1 + int(topo_features.shape[0])
        g = 8 if w0 % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, w0, 3, padding=1, bias=False),
            nn.GroupNorm(g, w0),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(w0, w0, 3, padding=1, bias=False),
            nn.GroupNorm(g, w0),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(w0, 4, 1),
        )
        self.res_scale = nn.Parameter(torch.full((1, 1, 1, 4), 0.10))

    @torch.no_grad()
    def init_bias_from_train(
        self,
        xt_trn_00z: torch.Tensor,
        y_trn_00z: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> None:
        """Warm-start exacto del sesgo estático 00Z usando SOLO muestras 00Z de train (cero fuga)."""
        if xt_trn_00z.shape[0] == 0:
            return
        dev = self.grid.device
        xt = xt_trn_00z.to(dev)
        yb = y_trn_00z.to(dev)
        B = xt.shape[0]
        x_up = F.grid_sample(
            xt.permute(0, 3, 1, 2), self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        x_phys = x_up * self.sd_x + self.mu_x
        rh_a = x_phys[..., 0:1] + self.lapse_rh * self.dem_delta_km
        t_a = x_phys[..., 1:2] + self.lapse_t * self.dem_delta_km
        anchor = torch.cat([rh_a, t_a, x_phys[..., 2:4]], dim=-1)
        diff = yb - anchor
        if weights is not None:
            wt = weights.to(dev, dtype=diff.dtype).view(B, 1, 1, 1)
            mean_diff = (diff * wt).sum(dim=0, keepdim=True) / (wt.sum() + 1e-8)
        else:
            mean_diff = diff.mean(dim=0, keepdim=True)
        self.bias_00z_norm.copy_(mean_diff / (self.anom_sd + 1e-6))

    def forward(self, xt: torch.Tensor, grad_norm: torch.Tensor, td_norm: torch.Tensor) -> torch.Tensor:
        B = xt.shape[0]
        grid_b = self.grid.expand(B, -1, -1, -1)
        raw_cat = torch.cat([xt.permute(0, 3, 1, 2), grad_norm, td_norm], dim=1)
        raw_up = F.grid_sample(raw_cat, grid_b, mode="bilinear", align_corners=True)

        x_bil_norm = raw_up[:, :4].permute(0, 2, 3, 1)
        eye = torch.eye(4, device=xt.device, dtype=xt.dtype)
        x_mix_norm = torch.einsum("bhwc,cv->bhwv", x_bil_norm, eye + self.delta_w)
        x_bil_phys = x_mix_norm * self.sd_x + self.mu_x

        rh_a = x_bil_phys[..., 0:1] + self.lapse_rh * self.dem_delta_km
        t_a = x_bil_phys[..., 1:2] + self.lapse_t * self.dem_delta_km
        anchor = torch.cat([rh_a, t_a, x_bil_phys[..., 2:4]], dim=-1)

        t_prior = raw_up[:, 1:2] + self.lapse_delta.expand(B, -1, -1, -1)
        rh_up_p = torch.clamp(raw_up[:, 0:1] * self.sd_x[0] + self.mu_x[0], 1.0, 100.0)
        t_up_c = torch.clamp((raw_up[:, 1:2] * self.sd_x[1] + self.mu_x[1]) - 273.15, -50.0, 50.0)
        a_m, b_m = 17.625, 243.04
        gamma = torch.log(rh_up_p / 100.0) + (a_m * t_up_c) / (b_m + t_up_c)
        td_up_c = torch.clamp((b_m * gamma) / (a_m - gamma), -60.0, 40.0)
        dkm_b = self.dem_delta_km.permute(0, 3, 1, 2).expand(B, -1, -1, -1)
        t_adj_c = torch.clamp(t_up_c - 6.5 * dkm_b, -50.0, 50.0)
        td_adj_c = torch.clamp(td_up_c - 1.5 * dkm_b, -60.0, 40.0)
        rh_mag = torch.clamp(
            100.0 * torch.exp((a_m * td_adj_c) / (b_m + td_adj_c)) / (torch.exp((a_m * t_adj_c) / (b_m + t_adj_c)) + 1e-6),
            1.0, 100.0,
        )
        rh_prior_norm = (rh_mag - self.mu_x[0]) / self.sd_x[0]

        topo_b = self.topo.expand(B, -1, -1, -1)
        cnn_in = torch.cat([raw_up, t_prior, rh_prior_norm, topo_b], dim=1)
        res_cnn = self.net(cnn_in).permute(0, 2, 3, 1) * self.res_scale

        return anchor + (self.bias_00z_norm + res_cnn) * self.anom_sd


def compute_decoupled_skill_loss(
    y_pred: torch.Tensor,
    yb: torch.Tensor,
    wb: torch.Tensor,
    hb: torch.Tensor,
    clim_rmse_trn_t: torch.Tensor,
    w00z: float = 0.125,
    lw_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Pérdida skill que desacopla h == 0 (peso w00z=1/8 exacto Kaggle) de h != 0 (01Z..23Z).
    Acepta tensores 4D (B, 70, 35, 4) o 5D (B, T, 70, 35, 4).
    """
    if y_pred.ndim == 5:
        B, T = y_pred.shape[:2]
        y_pred = y_pred.reshape(B * T, *y_pred.shape[2:])
        yb = yb.reshape(B * T, *yb.shape[2:])
        wb = wb.reshape(B * T)
        hb = hb.reshape(B * T)

    err_sq = ((y_pred - yb) ** 2).mean(dim=(1, 2))  # (N, 4)
    m0 = hb == 0
    m1 = ~m0

    def _term(mask: torch.Tensor) -> torch.Tensor:
        wm = wb[mask]
        mse = (err_sq[mask] * wm[:, None]).sum(dim=0) / (wm.sum() + 1e-8)
        st = torch.sqrt(mse + 1e-6) / clim_rmse_trn_t
        return st.mean() if lw_t is None else (st * lw_t).sum()

    has0, has1 = bool(m0.any()), bool(m1.any())
    if has0 and has1:
        # Parámetros disjuntos entre tronco principal (01..23Z) y branch_00z (00Z):
        # ambos en escala 1.0 constante para evitar jitter de norma de gradiente entre lotes.
        return _term(m1) + _term(m0)
    if has1:
        return _term(m1)
    return _term(m0)


class ZeroZStandaloneEnsemble(nn.Module):
    """
    Módulo 00Z 100 % desacoplado de los troncos 01Z..23Z: ensamble de K ramas `ZeroZPhysBranch`
    seguras para estación seca (delta_w congelado en 0 para evitar extrapolación lineal de RH,
    sesgo inicializado con pesos de recencia, entrenado exclusivamente sobre muestras h == 0).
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
        n_members: int = 3,
        w0: int = 24,
        dropout: float = 0.0,
        use_ridge: bool = False,
        ridge_rx: int = 80,
        ridge_ry: int = 80,
        ridge_weight: float = 0.65,
    ):
        super().__init__()
        self.n_members = int(n_members)
        self.w0 = int(w0)
        self.use_ridge = bool(use_ridge)
        self.ridge_weight = float(ridge_weight)
        self.branches = nn.ModuleList([
            ZeroZPhysBranch(
                grid, topo_features, lapse_delta_norm, dem_delta_km,
                mu_x, sd_x, anom_sd, w0=w0, dropout=dropout,
            )
            for _ in range(self.n_members)
        ])
        for br in self.branches:
            br.delta_w.requires_grad_(False)
        if self.use_ridge:
            self.ridge_branch = ZeroZRidgeBranch(grid, mu_x, sd_x, rx=ridge_rx, ry=ridge_ry)
        else:
            self.ridge_branch = None

    def forward(self, xt: torch.Tensor, grad_norm: torch.Tensor, td_norm: torch.Tensor) -> torch.Tensor:
        out = None
        for br in self.branches:
            y = br(xt, grad_norm, td_norm)
            y = torch.cat([y[..., :1].clamp(0.0, 100.0), y[..., 1:]], dim=-1)
            out = y if out is None else out + y
        out = out / float(self.n_members)
        if getattr(self, "ridge_branch", None) is not None:
            yr = self.ridge_branch(xt, grad_norm, td_norm)
            yr = torch.cat([yr[..., :1].clamp(0.0, 100.0), yr[..., 1:]], dim=-1)
            rw = float(self.ridge_weight)
            out = rw * yr + (1.0 - rw) * out
        return out


T0_SYN_DIM = 17 * 13 * 14  # xt(4) + wspd(1) + e_v(1) + depr(1) + grad(6) + td(1) = 3094


def extract_t0_synoptic_features_torch(
    xt_norm: torch.Tensor,
    grad_norm: torch.Tensor,
    td_norm: torch.Tensor,
    mu_x: torch.Tensor,
    sd_x: torch.Tensor,
) -> torch.Tensor:
    """Features físicas exclusivas de t=00Z (cero lags de ciclos previos): (B, 3094)."""
    B = xt_norm.shape[0]
    xt_phys = xt_norm * sd_x + mu_x
    u, v = xt_phys[..., 2:3], xt_phys[..., 3:4]
    wspd = torch.sqrt(u * u + v * v + 1e-6)
    tc = torch.clamp(xt_phys[..., 1:2] - 273.15, -60.0, 60.0)
    rhc = torch.clamp(xt_phys[..., 0:1], 1.0, 100.0)
    e_v = (rhc / 100.0) * 6.112 * torch.exp((17.67 * tc) / (tc + 243.5))
    gamma = torch.log(rhc / 100.0) + (17.625 * tc) / (243.04 + tc)
    td_c = torch.clamp((243.04 * gamma) / (17.625 - gamma), -60.0, 40.0)
    depr = tc - td_c
    return torch.cat(
        [
            xt_norm.reshape(B, -1),
            wspd.reshape(B, -1),
            e_v.reshape(B, -1),
            depr.reshape(B, -1),
            grad_norm.reshape(B, -1),
            td_norm.reshape(B, -1),
        ],
        dim=1,
    )


class ZeroZRidgeBranch(nn.Module):
    """
    Rama Dual-SVD Ridge en forma cerrada exclusiva para t=00Z (cero lags t-3/t-1/t+3).
    Pendiente 1.0 sobre GFS bilineal + bc0_bias + residual proyectado por EOFs -> seguro en estación seca.
    """

    def __init__(
        self,
        grid: torch.Tensor,
        mu_x: torch.Tensor,
        sd_x: torch.Tensor,
        rx: int = 80,
        ry: int = 80,
    ):
        super().__init__()
        self.rx = int(rx)
        self.ry = int(ry)
        self.register_buffer("grid", grid)
        self.register_buffer("mu_x", mu_x)
        self.register_buffer("sd_x", sd_x)

        self.mu_f = nn.Parameter(torch.zeros(1, T0_SYN_DIM), requires_grad=False)
        self.sd_f = nn.Parameter(torch.ones(1, T0_SYN_DIM), requires_grad=False)
        self.px = nn.Parameter(torch.zeros(T0_SYN_DIM, self.rx), requires_grad=False)
        self.by = nn.Parameter(torch.zeros(self.ry, 70 * 35 * 4), requires_grad=False)
        self.vsd = nn.Parameter(torch.ones(1, 1, 1, 4), requires_grad=False)
        self.bc0_bias = nn.Parameter(torch.zeros(1, 70, 35, 4), requires_grad=False)
        self.mx = nn.Parameter(torch.zeros(1, self.rx), requires_grad=False)
        self.my = nn.Parameter(torch.zeros(1, self.ry), requires_grad=False)
        self.w_mat = nn.Parameter(torch.zeros(self.rx, self.ry), requires_grad=False)

    @torch.no_grad()
    def fit_closed_form(
        self,
        xt_trn_00z: torch.Tensor,
        grad_trn_00z: torch.Tensor,
        td_trn_00z: torch.Tensor,
        y_trn_00z: torch.Tensor,
        weights: torch.Tensor | None = None,
        lam: float = 1200.0,
    ) -> None:
        N0 = xt_trn_00z.shape[0]
        if N0 < 2:
            return
        dev = self.grid.device
        xt = xt_trn_00z.to(dev)
        gb = grad_trn_00z.to(dev)
        tb = td_trn_00z.to(dev)
        y0 = y_trn_00z.to(dev)
        w = torch.ones(N0, device=dev, dtype=torch.float32) if weights is None else weights.to(dev, dtype=torch.float32)

        f_tr = extract_t0_synoptic_features_torch(xt, gb, tb, self.mu_x, self.sd_x)
        mu_f = f_tr.mean(dim=0, keepdim=True)
        sd_f = f_tr.std(dim=0, keepdim=True) + 1e-5
        Xn = (f_tr - mu_f) / sd_f
        self.mu_f.data.copy_(mu_f)
        self.sd_f.data.copy_(sd_f)

        xt_phys = xt * self.sd_x + self.mu_x
        x_up = F.grid_sample(
            xt_phys.permute(0, 3, 1, 2), self.grid.expand(N0, -1, -1, -1), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        wt = w.view(N0, 1, 1, 1)
        bc0 = ((y0 - x_up) * wt).sum(dim=0, keepdim=True) / (wt.sum() + 1e-8)
        self.bc0_bias.data.copy_(bc0)

        y_res = y0 - (x_up + bc0)
        vsd = torch.sqrt((y_res ** 2).mean(dim=(0, 1, 2)) + 1e-6).view(1, 1, 1, 4)
        self.vsd.data.copy_(vsd)
        yr_n = (y_res / vsd).reshape(N0, -1)

        erx = min(self.rx, N0 - 1, T0_SYN_DIM)
        ery = min(self.ry, N0 - 1, 70 * 35 * 4)
        _, _, Vx = torch.svd_lowrank(Xn, q=erx, niter=4)
        Px = torch.zeros(T0_SYN_DIM, self.rx, device=dev)
        Px[:, :erx] = Vx
        self.px.data.copy_(Px)

        _, _, Vy = torch.svd_lowrank(yr_n, q=ery, niter=4)
        By = torch.zeros(self.ry, 70 * 35 * 4, device=dev)
        By[:ery] = Vy.T
        self.by.data.copy_(By)

        Zx = (Xn @ Px).detach().cpu().numpy().astype("float64")
        Zy = (yr_n @ By.T).detach().cpu().numpy().astype("float64")
        wn = w.detach().cpu().numpy().astype("float64")
        ws = wn.sum() + 1e-8
        mx = (Zx * wn[:, None]).sum(axis=0, keepdims=True) / ws
        my = (Zy * wn[:, None]).sum(axis=0, keepdims=True) / ws
        Xc = Zx - mx
        Yc = Zy - my
        import numpy as _np

        W_sol = _np.linalg.solve((Xc * wn[:, None]).T @ Xc + float(lam) * _np.eye(self.rx), (Xc * wn[:, None]).T @ Yc)
        self.mx.data.copy_(torch.tensor(mx, dtype=torch.float32, device=dev))
        self.my.data.copy_(torch.tensor(my, dtype=torch.float32, device=dev))
        self.w_mat.data.copy_(torch.tensor(W_sol, dtype=torch.float32, device=dev))

    def forward(self, xt: torch.Tensor, grad_norm: torch.Tensor, td_norm: torch.Tensor) -> torch.Tensor:
        B = xt.shape[0]
        xt_phys = xt * self.sd_x + self.mu_x
        x_up = F.grid_sample(
            xt_phys.permute(0, 3, 1, 2), self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True
        ).permute(0, 2, 3, 1)
        f = extract_t0_synoptic_features_torch(xt, grad_norm, td_norm, self.mu_x, self.sd_x)
        zx = ((f - self.mu_f) / self.sd_f) @ self.px
        pred_c = self.my + (zx - self.mx) @ self.w_mat
        pred_r = (pred_c @ self.by).reshape(B, 70, 35, 4) * self.vsd
        return x_up + self.bc0_bias + pred_r
