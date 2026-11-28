"""
Suite 2.5D Diaria Espaciotemporal con Rama Física 00Z (Equipo PASSWORD · plan-ataque).

Basada en dos descubrimientos verificados en `data/train.npz` y `data/test.npz`:
  1. Cada día UTC [00Z..23Z] es una corrida WRF de 24 h inicializada desde GFS a las 00Z
     (123/123 días en train sin outliers; 33/33 días completos de 24 h en test; incluso los
     días faltantes son días UTC completos 00Z..23Z).
  2. A las 00Z (12.5 % de las horas evaluadas en Kaggle), Y(00Z) ≈ wrfinput interpolado
     bilinealmente desde GFS(00Z) sobre el DEM 3 km (corr U=0.968, V=0.953; RMSE T=0.31 K,
     U=0.28 m/s, V=0.21 m/s tras sesgo por píxel), mientras 01Z..23Z es spin-up mesoescala.

Arquitecturas 2.5D Diarias (procesan días completos [00Z..23Z] sin cruzar resets 23Z->00Z):
  - ZeroZPhysBranch: rama física dedicada y fuertemente regularizada SOLO para h == 0
    (ancla bilineal GFS(00Z) + mezcla lineal 4x4 + lapse-rate + sesgo normalizado por píxel +
    mini-CNN residual w=24 con dropout=0.20, sin contaminación de lags ni de 01Z..23Z).
  - HourFiLM: modulación escala/desplazamiento por hora lead (0..23) tras el cold-start 00Z.
  - 4 familias estructuralmente diversas:
      1. DirectResDailySeqUNetV8    ('daily_sequnet')
      2. DirectResDailySeqCNXUNetV8 ('daily_seqcnx')
      3. DirectResDailySeqAxialV8   ('daily_seqaxial')
      4. DirectResDailySeqFNOV8     ('daily_seqfno')
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from seq_model import TemporalAttnBlock1D, TemporalResBlock1D
from train_v7 import CompactResBlock, ConvNeXtBlock2D, FNOBlock2D, GFS2WRFCrossAttention
from train_v8 import AxialAttentionBlock2D, _DirectResBaseV8, make_wind_head
from zero_z import ZeroZPhysBranch


class HourFiLM(nn.Module):
    """Modulación FiLM ligera por hora lead UTC (0..23) para capturar la física de spin-up WRF."""

    def __init__(self, channels: int, emb_dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(24, emb_dim)
        self.proj = nn.Linear(emb_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W), h: (N,)
        gb = self.proj(self.emb(h))
        gamma, beta = gb.chunk(2, dim=-1)
        return x * (1.0 + gamma[..., None, None]) + beta[..., None, None]


class _DailySeqBaseV8(_DirectResBaseV8):
    """Base común para la suite 2.5D diaria [00Z..23Z] con ZeroZPhysBranch."""

    is_sequence_model: bool = True
    is_daily_sequence: bool = True

    def __init__(
        self,
        grid: torch.Tensor,
        topo_features: torch.Tensor,
        lapse_delta_norm: torch.Tensor,
        dem_delta_km: torch.Tensor,
        mu_x: torch.Tensor,
        sd_x: torch.Tensor,
        anom_sd: torch.Tensor,
        dropout: float = 0.14,
        wind_head: bool = False,
        adaptive_anchor: bool = False,
    ):
        super().__init__(
            grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            dropout=dropout, wind_head=wind_head, adaptive_anchor=adaptive_anchor,
        )
        self.branch_00z = ZeroZPhysBranch(
            grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            w0=24, dropout=max(dropout, 0.20),
        )

    def _route_outputs(
        self,
        y_main: torch.Tensor,
        xt: torch.Tensor,
        grad_norm: torch.Tensor,
        td_norm: torch.Tensor,
        h_f: torch.Tensor,
    ) -> torch.Tensor:
        # Reemplaza estrictamente los frames con h == 0 por la salida de ZeroZPhysBranch
        m0 = h_f == 0
        if not bool(m0.any()):
            return y_main
        y_00z = self.branch_00z(xt[m0], grad_norm[m0], td_norm[m0])
        out = y_main.clone()
        out[m0] = y_00z
        return out

    def forward(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        if w_norm.ndim == 6:
            return self.forward_seq(w_norm, m24_norm, s24_norm, grad_norm, td_norm, h)
        y = self.forward_seq(
            w_norm.unsqueeze(0), m24_norm.unsqueeze(0), s24_norm.unsqueeze(0),
            grad_norm.unsqueeze(0), td_norm.unsqueeze(0), h.unsqueeze(0),
        )
        return y.squeeze(0)


class DirectResDailySeqUNetV8(_DailySeqBaseV8):
    """Familia Diaria 1: U-Net 3 niveles + HourFiLM + TemporalConv/Attn en [00Z..23Z] + ZeroZPhysBranch."""

    def __init__(self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                 w: int = 64, dropout: float = 0.14, wind_head: bool = False, adaptive_anchor: bool = False):
        super().__init__(grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                         dropout, wind_head, adaptive_anchor)
        g1 = 8 if w % 8 == 0 else 4
        g2 = 8 if (w * 2) % 8 == 0 else 4
        self.gfs_enc = nn.Sequential(
            nn.Conv2d(98, w, 3, padding=1, bias=False), nn.GroupNorm(g1, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5), CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(w + 37 + self.n_topo, w, 3, padding=1, bias=False), nn.GroupNorm(g1, w), nn.GELU(),
            CompactResBlock(w, dropout),
        )
        self.film1 = HourFiLM(w)
        self.enc2 = nn.Sequential(
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(g2, w * 2), nn.GELU(),
            CompactResBlock(w * 2, dropout),
        )
        self.film2 = HourFiLM(w * 2)
        self.temp_e2 = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.enc3 = nn.Sequential(
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(g2, w * 2), nn.GELU(),
            CompactResBlock(w * 2, dropout * 1.2),
        )
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w * 2, gfs_ch=w, d_attn=64, num_heads=4)
        self.temp_bn_attn = TemporalAttnBlock1D(w * 2, num_heads=4, max_rel=23, dropout=dropout)
        self.temp_bn_conv = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.dec2 = nn.Sequential(
            nn.Conv2d(w * 4, w * 2, 3, padding=1, bias=False), nn.GroupNorm(g2, w * 2), nn.GELU(),
            CompactResBlock(w * 2, dropout),
        )
        self.temp_d2 = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.dec1 = nn.Sequential(
            nn.Conv2d(w * 3, w, 3, padding=1, bias=False), nn.GroupNorm(g1, w), nn.GELU(),
            CompactResBlock(w, dropout * 0.5),
        )
        self.film_out = HourFiLM(w)
        self.temp_d1 = TemporalResBlock1D(w, k=3, dropout=dropout * 0.5)

        head_in = w + 2 + self.n_topo
        self.head_thermo = nn.Sequential(nn.Conv2d(head_in, w // 2, 3, padding=1), nn.GELU(), nn.Conv2d(w // 2, 2, 1))
        self.head_wind = make_wind_head(head_in, w // 2, wind_head)

    def forward_seq(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        B, T = w_norm.shape[:2]
        BT = B * T
        w_f = w_norm.reshape(BT, *w_norm.shape[2:])
        m_f = m24_norm.reshape(BT, *m24_norm.shape[2:])
        s_f = s24_norm.reshape(BT, *s24_norm.shape[2:])
        g_f = grad_norm.reshape(BT, *grad_norm.shape[2:])
        t_f = td_norm.reshape(BT, *td_norm.shape[2:])
        h_f = h.reshape(BT)

        gfs_full, xt, h_vec = self._encode_inputs(w_f, m_f, s_f, g_f, t_f, h_f)
        f_low = self.gfs_enc(gfs_full)
        fused, topo_b, oro_feats = self._fuse(f_low, xt, m_f, s_f, g_f, t_f, h_vec)

        s1 = self.film1(self.enc1(fused), h_f)
        s2 = self.film2(self.enc2(s1), h_f)
        s2 = self.temp_e2(s2.reshape(B, T, *s2.shape[1:])).reshape(BT, *s2.shape[1:])

        s3 = self.cross_attn(self.enc3(s2), f_low)
        s3 = self.temp_bn_conv(self.temp_bn_attn(s3.reshape(B, T, *s3.shape[1:]))).reshape(BT, *s3.shape[1:])

        d2 = self.dec2(torch.cat([s2, F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        d2 = self.temp_d2(d2.reshape(B, T, *d2.shape[1:])).reshape(BT, *d2.shape[1:])

        d1 = self.film_out(self.dec1(torch.cat([s1, F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=True)], dim=1)), h_f)
        d1 = self.temp_d1(d1.reshape(B, T, *d1.shape[1:])).reshape(BT, *d1.shape[1:])

        head_in = torch.cat([d1, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_main = self._apply_anchor(w_f, xt, h_f, res)
        return self._route_outputs(y_main, xt, g_f, t_f, h_f).reshape(B, T, 70, 35, 4)


class DirectResDailySeqCNXUNetV8(_DailySeqBaseV8):
    """Familia Diaria 2: U-Net 3 niveles con bloques ConvNeXt 7x7 dilatados + TemporalConv/Attn + ZeroZPhysBranch."""

    def __init__(self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                 w: int = 64, dropout: float = 0.14, wind_head: bool = False, adaptive_anchor: bool = False):
        super().__init__(grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                         dropout, wind_head, adaptive_anchor)
        self.gfs_enc = nn.Sequential(
            nn.Conv2d(98, w, 3, padding=1), nn.GroupNorm(1, w), nn.GELU(),
            ConvNeXtBlock2D(w, 5, 1, 2, dropout * 0.5), ConvNeXtBlock2D(w, 5, 1, 2, dropout * 0.5),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(w + 37 + self.n_topo, w, 3, padding=1), nn.GroupNorm(1, w), nn.GELU(),
            ConvNeXtBlock2D(w, 7, 1, 3, dropout), ConvNeXtBlock2D(w, 7, 2, 3, dropout),
        )
        self.film1 = HourFiLM(w)
        self.enc2 = nn.Sequential(
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.GroupNorm(1, w * 2), nn.GELU(),
            ConvNeXtBlock2D(w * 2, 7, 1, 3, dropout),
        )
        self.film2 = HourFiLM(w * 2)
        self.temp_e2 = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.enc3 = nn.Sequential(
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1), nn.GroupNorm(1, w * 2), nn.GELU(),
            ConvNeXtBlock2D(w * 2, 5, 1, 3, dropout * 1.2),
        )
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w * 2, gfs_ch=w, d_attn=64, num_heads=4)
        self.temp_bn_attn = TemporalAttnBlock1D(w * 2, num_heads=4, max_rel=23, dropout=dropout)
        self.temp_bn_conv = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.dec2 = nn.Sequential(
            nn.Conv2d(w * 4, w * 2, 1), nn.GroupNorm(1, w * 2), nn.GELU(),
            ConvNeXtBlock2D(w * 2, 7, 1, 2, dropout),
        )
        self.temp_d2 = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.dec1 = nn.Sequential(
            nn.Conv2d(w * 3, w, 1), nn.GroupNorm(1, w), nn.GELU(),
            ConvNeXtBlock2D(w, 7, 1, 2, dropout * 0.5), ConvNeXtBlock2D(w, 5, 1, 2, dropout * 0.5),
        )
        self.film_out = HourFiLM(w)
        self.temp_d1 = TemporalResBlock1D(w, k=3, dropout=dropout * 0.5)

        head_in = w + 2 + self.n_topo
        self.head_thermo = nn.Sequential(nn.Conv2d(head_in, w // 2, 3, padding=1), nn.GELU(), nn.Conv2d(w // 2, 2, 1))
        self.head_wind = make_wind_head(head_in, w // 2, wind_head)

    def forward_seq(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        B, T = w_norm.shape[:2]
        BT = B * T
        w_f = w_norm.reshape(BT, *w_norm.shape[2:])
        m_f = m24_norm.reshape(BT, *m24_norm.shape[2:])
        s_f = s24_norm.reshape(BT, *s24_norm.shape[2:])
        g_f = grad_norm.reshape(BT, *grad_norm.shape[2:])
        t_f = td_norm.reshape(BT, *td_norm.shape[2:])
        h_f = h.reshape(BT)

        gfs_full, xt, h_vec = self._encode_inputs(w_f, m_f, s_f, g_f, t_f, h_f)
        f_low = self.gfs_enc(gfs_full)
        fused, topo_b, oro_feats = self._fuse(f_low, xt, m_f, s_f, g_f, t_f, h_vec)

        s1 = self.film1(self.enc1(fused), h_f)
        s2 = self.film2(self.enc2(s1), h_f)
        s2 = self.temp_e2(s2.reshape(B, T, *s2.shape[1:])).reshape(BT, *s2.shape[1:])

        s3 = self.cross_attn(self.enc3(s2), f_low)
        s3 = self.temp_bn_conv(self.temp_bn_attn(s3.reshape(B, T, *s3.shape[1:]))).reshape(BT, *s3.shape[1:])

        d2 = self.dec2(torch.cat([s2, F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        d2 = self.temp_d2(d2.reshape(B, T, *d2.shape[1:])).reshape(BT, *d2.shape[1:])

        d1 = self.film_out(self.dec1(torch.cat([s1, F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=True)], dim=1)), h_f)
        d1 = self.temp_d1(d1.reshape(B, T, *d1.shape[1:])).reshape(BT, *d1.shape[1:])

        head_in = torch.cat([d1, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_main = self._apply_anchor(w_f, xt, h_f, res)
        return self._route_outputs(y_main, xt, g_f, t_f, h_f).reshape(B, T, 70, 35, 4)


class DirectResDailySeqAxialV8(_DailySeqBaseV8):
    """Familia Diaria 3: Atención 3D Factorizada (Axial E-O + N-S en 35x18 + Tiempo [00Z..23Z]) + ZeroZPhysBranch."""

    def __init__(self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                 w: int = 64, dropout: float = 0.14, wind_head: bool = False, adaptive_anchor: bool = False):
        super().__init__(grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                         dropout, wind_head, adaptive_anchor)
        g = 8 if w % 8 == 0 else 4
        self.gfs_stem = nn.Sequential(
            nn.Conv2d(98, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5), CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.stem_hi = nn.Sequential(
            nn.Conv2d(w + 37 + self.n_topo, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.film_hi = HourFiLM(w)
        self.down = nn.Sequential(nn.Conv2d(w, w, 3, stride=2, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU())
        self.ax1 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.t1 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.ax2 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.t_attn = TemporalAttnBlock1D(w, num_heads=4, max_rel=23, dropout=dropout)
        self.ax3 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.t2 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.ax4 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w, gfs_ch=w, d_attn=64, num_heads=4)
        self.dec = nn.Sequential(
            nn.Conv2d(w * 2, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.film_out = HourFiLM(w)
        self.t_out = TemporalResBlock1D(w, k=3, dropout=dropout * 0.5)

        head_in = w + 2 + self.n_topo
        self.head_thermo = nn.Sequential(nn.Conv2d(head_in, w // 2, 3, padding=1), nn.GELU(), nn.Conv2d(w // 2, 2, 1))
        self.head_wind = make_wind_head(head_in, w // 2, wind_head)

    def forward_seq(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        B, T = w_norm.shape[:2]
        BT = B * T
        w_f = w_norm.reshape(BT, *w_norm.shape[2:])
        m_f = m24_norm.reshape(BT, *m24_norm.shape[2:])
        s_f = s24_norm.reshape(BT, *s24_norm.shape[2:])
        g_f = grad_norm.reshape(BT, *grad_norm.shape[2:])
        t_f = td_norm.reshape(BT, *td_norm.shape[2:])
        h_f = h.reshape(BT)

        gfs_full, xt, h_vec = self._encode_inputs(w_f, m_f, s_f, g_f, t_f, h_f)
        f_low = self.gfs_stem(gfs_full)
        fused, topo_b, oro_feats = self._fuse(f_low, xt, m_f, s_f, g_f, t_f, h_vec)
        s_hi = self.film_hi(self.stem_hi(fused), h_f)

        z = self.ax1(self.down(s_hi))
        z = self.t1(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.ax2(z)
        z = self.t_attn(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.ax3(z)
        z = self.t2(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.cross_attn(self.ax4(z), f_low)

        feat = self.film_out(self.dec(torch.cat([s_hi, F.interpolate(z, size=s_hi.shape[-2:], mode="bilinear", align_corners=True)], dim=1)), h_f)
        feat = self.t_out(feat.reshape(B, T, *feat.shape[1:])).reshape(BT, *feat.shape[1:])

        head_in = torch.cat([feat, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_main = self._apply_anchor(w_f, xt, h_f, res)
        return self._route_outputs(y_main, xt, g_f, t_f, h_f).reshape(B, T, 70, 35, 4)


class DirectResDailySeqFNOV8(_DailySeqBaseV8):
    """Familia Diaria 4: Operador Neural de Fourier 2.5D (FNO 2D + Mezcla Temporal 1D) + ZeroZPhysBranch."""

    def __init__(self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                 w: int = 32, dropout: float = 0.16, wind_head: bool = False, adaptive_anchor: bool = False):
        super().__init__(grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
                         dropout, wind_head, adaptive_anchor)
        g = 8 if w % 8 == 0 else 4
        self.gfs_stem = nn.Sequential(
            nn.Conv2d(98, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            FNOBlock2D(w, modes1=5, modes2=4, dropout=dropout * 0.5),
        )
        self.lift = nn.Sequential(nn.Conv2d(w + 37 + self.n_topo, w, 1, bias=False), nn.GroupNorm(g, w), nn.GELU())
        self.film_in = HourFiLM(w)
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w, gfs_ch=w, d_attn=32, num_heads=4)
        self.fno1 = FNOBlock2D(w, 12, 8, dropout)
        self.t1 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.fno2 = FNOBlock2D(w, 12, 8, dropout)
        self.t2 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.fno3 = FNOBlock2D(w, 8, 6, dropout)
        self.film_out = HourFiLM(w)
        self.t3 = TemporalResBlock1D(w, k=3, dropout=dropout * 0.5)

        head_in = w + 2 + self.n_topo
        self.head_thermo = nn.Sequential(nn.Conv2d(head_in, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 2, 1))
        self.head_wind = make_wind_head(head_in, w, wind_head)

    def forward_seq(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        B, T = w_norm.shape[:2]
        BT = B * T
        w_f = w_norm.reshape(BT, *w_norm.shape[2:])
        m_f = m24_norm.reshape(BT, *m24_norm.shape[2:])
        s_f = s24_norm.reshape(BT, *s24_norm.shape[2:])
        g_f = grad_norm.reshape(BT, *grad_norm.shape[2:])
        t_f = td_norm.reshape(BT, *td_norm.shape[2:])
        h_f = h.reshape(BT)

        gfs_full, xt, h_vec = self._encode_inputs(w_f, m_f, s_f, g_f, t_f, h_f)
        f_low = self.gfs_stem(gfs_full)
        fused, topo_b, oro_feats = self._fuse(f_low, xt, m_f, s_f, g_f, t_f, h_vec)
        z = self.cross_attn(self.film_in(self.lift(fused), h_f), f_low)
        z = self.fno1(z)
        z = self.t1(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.fno2(z)
        z = self.t2(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.film_out(self.fno3(z), h_f)
        z = self.t3(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])

        head_in = torch.cat([z, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_main = self._apply_anchor(w_f, xt, h_f, res)
        return self._route_outputs(y_main, xt, g_f, t_f, h_f).reshape(B, T, 70, 35, 4)


DAILY_SEQ_CLASSES = {
    "daily_sequnet": DirectResDailySeqUNetV8,
    "daily_seqcnx": DirectResDailySeqCNXUNetV8,
    "daily_seqaxial": DirectResDailySeqAxialV8,
    "daily_seqfno": DirectResDailySeqFNOV8,
}


def split_daily_runs(times: Sequence[str], max_gap_h: int = 4) -> List[np.ndarray]:
    """
    Agrupa `times` ('YYYYMMDDHH') por día UTC (YYYYMMDD), rompiendo también si hay saltos > max_gap_h.
    Garantiza que NINGUNA secuencia cruce el reinicio diario WRF 23Z -> 00Z.
    """
    t = np.asarray(times).astype(str)
    n = len(t)
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=np.int64)]
    days = np.array([s[:8] for s in t])
    hrs = pd.to_datetime(t, format="%Y%m%d%H").values.astype("datetime64[h]").astype(np.int64)
    day_change = days[1:] != days[:-1]
    gap_break = np.diff(hrs) > max_gap_h
    breaks = np.where(day_change | gap_break)[0] + 1
    return [arr.astype(np.int64) for arr in np.split(np.arange(n), breaks) if len(arr) > 0]


def predict_daily_seq_v8(
    model: nn.Module,
    Wn: np.ndarray,
    Mn: np.ndarray,
    Sn: np.ndarray,
    Gn: np.ndarray,
    Tn: np.ndarray,
    h_all: np.ndarray,
    times: Sequence[str],
    device: str,
    max_gap_h: int = 4,
    batch_days: int = 2,
) -> np.ndarray:
    """
    Predicción por corridas diarias completas [00Z..23Z] (agrupa días del mismo largo en lotes).
    Devuelve Y (N, 70, 35, 4) float32 con RH recortado a [0, 100].
    """
    model.eval()
    N = len(Wn)
    out = np.zeros((N, 70, 35, 4), dtype=np.float32)
    runs = split_daily_runs(times, max_gap_h=max_gap_h)

    # Agrupar por longitud para procesar en batch los días completos de 24 h
    by_len = {}
    for run in runs:
        by_len.setdefault(len(run), []).append(run)

    with torch.no_grad():
        for length, group in by_len.items():
            for i in range(0, len(group), batch_days):
                chunk = group[i : i + batch_days]
                b_idx = np.stack(chunk, axis=0)  # (B, L)
                xb = torch.tensor(Wn[b_idx], dtype=torch.float32, device=device)
                mb = torch.tensor(Mn[b_idx], dtype=torch.float32, device=device)
                sb = torch.tensor(Sn[b_idx], dtype=torch.float32, device=device)
                gb = torch.tensor(Gn[b_idx], dtype=torch.float32, device=device)
                tb = torch.tensor(Tn[b_idx], dtype=torch.float32, device=device)
                hb = torch.tensor(h_all[b_idx], dtype=torch.long, device=device)
                yb = model(xb, mb, sb, gb, tb, hb).cpu().numpy()  # (B, L, 70, 35, 4)
                for b_i, run in enumerate(chunk):
                    out[run] = yb[b_i]

    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out
