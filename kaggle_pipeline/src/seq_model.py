"""
Suite 2.5D Espaciotemporal por Ventanas Deslizantes (`T=16`, 4x TTA solapada) — Equipo PASSWORD.

Combina:
  - Contexto espaciotemporal continuo a través de medianoche (ventanas T=16, stride_val=4 -> 4x TTA).
  - Soporte opcional para `ZeroZPhysBranch` (`zero_z=True`, rama física dedicada SOLO a h == 0
    sin contaminación de lags ni de 01Z..23Z) y `AdaptivePhysicalAnchor`.
  - 4 familias arquitectónicas estructuralmente diversas:
      1. DirectResSeqUNetV8    ('sequnet')  : U-Net 3 niveles (ResBlock+SE) + TemporalConv/Attn
      2. DirectResSeqCNXUNetV8 ('seqcnx')   : U-Net 3 niveles ConvNeXt 7x7 dilatado + TemporalConv/Attn
      3. DirectResSeqAxialV8   ('seqaxial') : Atención 3D factorizada (Axial E-O x N-S x Tiempo)
      4. DirectResSeqFNOV8     ('seqfno')   : Operador Neural de Fourier 2.5D (FNO 2D + Temporal 1D)
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_v7 import CompactResBlock, ConvNeXtBlock2D, FNOBlock2D, GFS2WRFCrossAttention
from train_v8 import AxialAttentionBlock2D, _DirectResBaseV8, make_wind_head


class TemporalResBlock1D(nn.Module):
    """Convolución temporal depthwise 1D + mezcla puntual residual a lo largo del eje T."""

    def __init__(self, dim: int, k: int = 5, dropout: float = 0.10):
        super().__init__()
        groups = 8 if dim % 8 == 0 else 4
        self.norm = nn.GroupNorm(groups, dim)
        self.dw = nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2, groups=dim, padding_mode="replicate")
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.pw = nn.Conv1d(dim, dim, kernel_size=1)
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, 1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        if T <= 1:
            return x
        xn = self.norm(x.reshape(B * T, C, H, W)).reshape(B, T, C, H, W)
        xt = xn.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T)
        y = self.pw(self.drop(self.act(self.dw(xt))))
        y = y.reshape(B, H, W, C, T).permute(0, 4, 3, 1, 2)
        return x + self.gamma * y


class TemporalAttnBlock1D(nn.Module):
    """Auto-atención temporal multi-cabeza con sesgo posicional relativo aprendible sobre el eje T."""

    def __init__(self, dim: int, num_heads: int = 4, max_rel: int = 15, dropout: float = 0.12):
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} no divisible entre num_heads={num_heads}"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.max_rel = max_rel
        self.attn_drop = min(dropout, 0.08)

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.rel_bias = nn.Embedding(2 * max_rel + 1, num_heads)
        nn.init.zeros_(self.rel_bias.weight)
        self.proj = nn.Linear(dim, dim)
        self.gamma1 = nn.Parameter(1e-2 * torch.ones(1, 1, dim, 1, 1))

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(dim * 2, dim),
        )
        self.gamma2 = nn.Parameter(1e-2 * torch.ones(1, 1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        if T <= 1:
            return x
        N = B * H * W
        tokens = x.permute(0, 3, 4, 1, 2).reshape(N, T, C)
        xn = self.norm1(tokens)
        qkv = self.qkv(xn).reshape(N, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        pos = torch.arange(T, device=x.device)
        rel = (pos[:, None] - pos[None, :]).clamp(-self.max_rel, self.max_rel) + self.max_rel
        bias = self.rel_bias(rel).permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.attn_drop if self.training else 0.0
        )
        attn_out = self.proj(attn_out.transpose(1, 2).reshape(N, T, C))
        attn_5d = attn_out.reshape(B, H, W, T, C).permute(0, 3, 4, 1, 2)
        x = x + self.gamma1 * attn_5d

        tokens2 = x.permute(0, 3, 4, 1, 2).reshape(N, T, C)
        ffn_out = self.ffn(self.norm2(tokens2)).reshape(B, H, W, T, C).permute(0, 3, 4, 1, 2)
        return x + self.gamma2 * ffn_out


class _SeqBaseV8(_DirectResBaseV8):
    """Base común para la suite 2.5D por ventanas deslizantes (T=16, 4x TTA)."""

    is_sequence_model: bool = True

    def forward(self, w_norm, m24_norm, s24_norm, grad_norm, td_norm, h):
        if w_norm.ndim == 6:
            return self.forward_seq(w_norm, m24_norm, s24_norm, grad_norm, td_norm, h)
        y = self.forward_seq(
            w_norm.unsqueeze(0), m24_norm.unsqueeze(0), s24_norm.unsqueeze(0),
            grad_norm.unsqueeze(0), td_norm.unsqueeze(0), h.unsqueeze(0),
        )
        return y.squeeze(0)


class DirectResSeqUNetV8(_SeqBaseV8):
    """Familia 2.5D 1: U-Net 3 niveles + mezcla temporal 1D + atención temporal en 18x9."""

    def __init__(
        self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
        w: int = 64, dropout: float = 0.14, wind_head: bool = False,
        adaptive_anchor: bool = False, zero_z: bool = False,
        bc_anchor: bool = False, hour_film: bool = False, phys_extra: bool = False,
    ):
        super().__init__(
            grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            dropout=dropout, wind_head=wind_head, adaptive_anchor=adaptive_anchor, zero_z=zero_z,
            bc_anchor=bc_anchor, hour_film=hour_film, phys_extra=phys_extra,
        )
        g1 = 8 if w % 8 == 0 else 4
        g2 = 8 if (w * 2) % 8 == 0 else 4
        self.gfs_enc = nn.Sequential(
            nn.Conv2d(self.gfs_in_ch, w, 3, padding=1, bias=False), nn.GroupNorm(g1, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5), CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(w + 37 + self.n_topo + self.hi_extra_ch, w, 3, padding=1, bias=False), nn.GroupNorm(g1, w), nn.GELU(),
            CompactResBlock(w, dropout),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(g2, w * 2), nn.GELU(),
            CompactResBlock(w * 2, dropout),
        )
        self.temp_e2 = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.enc3 = nn.Sequential(
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(g2, w * 2), nn.GELU(),
            CompactResBlock(w * 2, dropout * 1.2),
        )
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w * 2, gfs_ch=w, d_attn=64, num_heads=4)
        self.temp_bn_attn = TemporalAttnBlock1D(w * 2, num_heads=4, max_rel=15, dropout=dropout)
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

        s1 = self.enc1(fused)
        s2 = self.enc2(s1)
        s2 = self.temp_e2(s2.reshape(B, T, *s2.shape[1:])).reshape(BT, *s2.shape[1:])

        s3 = self.cross_attn(self.enc3(s2), f_low)
        s3 = self.temp_bn_conv(self.temp_bn_attn(s3.reshape(B, T, *s3.shape[1:]))).reshape(BT, *s3.shape[1:])

        d2 = self.dec2(torch.cat([s2, F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        d2 = self.temp_d2(d2.reshape(B, T, *d2.shape[1:])).reshape(BT, *d2.shape[1:])

        d1 = self.dec1(torch.cat([s1, F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        d1 = self.temp_d1(d1.reshape(B, T, *d1.shape[1:])).reshape(BT, *d1.shape[1:])

        head_in = torch.cat([d1, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_f = self._apply_anchor(w_f, xt, h_f, res, g_f, t_f)
        return y_f.reshape(B, T, 70, 35, 4)


class DirectResSeqCNXUNetV8(_SeqBaseV8):
    """Familia 2.5D 2: U-Net 3 niveles ConvNeXt 7x7 dilatado + mezcla temporal 1D + atención temporal."""

    def __init__(
        self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
        w: int = 64, dropout: float = 0.14, wind_head: bool = False,
        adaptive_anchor: bool = False, zero_z: bool = False,
        bc_anchor: bool = False, hour_film: bool = False, phys_extra: bool = False,
    ):
        super().__init__(
            grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            dropout=dropout, wind_head=wind_head, adaptive_anchor=adaptive_anchor, zero_z=zero_z,
            bc_anchor=bc_anchor, hour_film=hour_film, phys_extra=phys_extra,
        )
        self.gfs_enc = nn.Sequential(
            nn.Conv2d(self.gfs_in_ch, w, 3, padding=1), nn.GroupNorm(1, w), nn.GELU(),
            ConvNeXtBlock2D(w, 5, 1, 2, dropout * 0.5), ConvNeXtBlock2D(w, 5, 1, 2, dropout * 0.5),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(w + 37 + self.n_topo + self.hi_extra_ch, w, 3, padding=1), nn.GroupNorm(1, w), nn.GELU(),
            ConvNeXtBlock2D(w, 7, 1, 3, dropout), ConvNeXtBlock2D(w, 7, 2, 3, dropout),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.GroupNorm(1, w * 2), nn.GELU(),
            ConvNeXtBlock2D(w * 2, 7, 1, 3, dropout),
        )
        self.temp_e2 = TemporalResBlock1D(w * 2, k=5, dropout=dropout)

        self.enc3 = nn.Sequential(
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1), nn.GroupNorm(1, w * 2), nn.GELU(),
            ConvNeXtBlock2D(w * 2, 5, 1, 3, dropout * 1.2),
        )
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w * 2, gfs_ch=w, d_attn=64, num_heads=4)
        self.temp_bn_attn = TemporalAttnBlock1D(w * 2, num_heads=4, max_rel=15, dropout=dropout)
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

        s1 = self.enc1(fused)
        s2 = self.enc2(s1)
        s2 = self.temp_e2(s2.reshape(B, T, *s2.shape[1:])).reshape(BT, *s2.shape[1:])

        s3 = self.cross_attn(self.enc3(s2), f_low)
        s3 = self.temp_bn_conv(self.temp_bn_attn(s3.reshape(B, T, *s3.shape[1:]))).reshape(BT, *s3.shape[1:])

        d2 = self.dec2(torch.cat([s2, F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        d2 = self.temp_d2(d2.reshape(B, T, *d2.shape[1:])).reshape(BT, *d2.shape[1:])

        d1 = self.dec1(torch.cat([s1, F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        d1 = self.temp_d1(d1.reshape(B, T, *d1.shape[1:])).reshape(BT, *d1.shape[1:])

        head_in = torch.cat([d1, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_f = self._apply_anchor(w_f, xt, h_f, res, g_f, t_f)
        return y_f.reshape(B, T, 70, 35, 4)


class DirectResSeqAxialV8(_SeqBaseV8):
    """Familia 2.5D 3: Atención 3D factorizada (Axial E-O x N-S en 35x18 + Tiempo T=16)."""

    def __init__(
        self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
        w: int = 64, dropout: float = 0.14, wind_head: bool = False,
        adaptive_anchor: bool = False, zero_z: bool = False,
        bc_anchor: bool = False, hour_film: bool = False, phys_extra: bool = False,
    ):
        super().__init__(
            grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            dropout=dropout, wind_head=wind_head, adaptive_anchor=adaptive_anchor, zero_z=zero_z,
            bc_anchor=bc_anchor, hour_film=hour_film, phys_extra=phys_extra,
        )
        g = 8 if w % 8 == 0 else 4
        self.gfs_stem = nn.Sequential(
            nn.Conv2d(self.gfs_in_ch, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5), CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.stem_hi = nn.Sequential(
            nn.Conv2d(w + 37 + self.n_topo + self.hi_extra_ch, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5),
        )
        self.down = nn.Sequential(nn.Conv2d(w, w, 3, stride=2, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU())
        self.ax1 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.t1 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.ax2 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.t_attn = TemporalAttnBlock1D(w, num_heads=4, max_rel=15, dropout=dropout)
        self.ax3 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.t2 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.ax4 = AxialAttentionBlock2D(w, h_size=35, w_size=18, num_heads=4, dropout=dropout)
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w, gfs_ch=w, d_attn=64, num_heads=4)
        self.dec = nn.Sequential(
            nn.Conv2d(w * 2, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            CompactResBlock(w, dropout=dropout * 0.5),
        )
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
        s_hi = self.stem_hi(fused)

        z = self.ax1(self.down(s_hi))
        z = self.t1(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.ax2(z)
        z = self.t_attn(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.ax3(z)
        z = self.t2(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.cross_attn(self.ax4(z), f_low)

        feat = self.dec(torch.cat([s_hi, F.interpolate(z, size=s_hi.shape[-2:], mode="bilinear", align_corners=True)], dim=1))
        feat = self.t_out(feat.reshape(B, T, *feat.shape[1:])).reshape(BT, *feat.shape[1:])

        head_in = torch.cat([feat, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_f = self._apply_anchor(w_f, xt, h_f, res, g_f, t_f)
        return y_f.reshape(B, T, 70, 35, 4)


class DirectResSeqFNOV8(_SeqBaseV8):
    """Familia 2.5D 4: Operador Neural de Fourier 2.5D (FNO 2D + Mezcla Temporal 1D)."""

    def __init__(
        self, grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
        w: int = 32, dropout: float = 0.16, wind_head: bool = False,
        adaptive_anchor: bool = False, zero_z: bool = False,
        bc_anchor: bool = False, hour_film: bool = False, phys_extra: bool = False,
    ):
        super().__init__(
            grid, topo_features, lapse_delta_norm, dem_delta_km, mu_x, sd_x, anom_sd,
            dropout=dropout, wind_head=wind_head, adaptive_anchor=adaptive_anchor, zero_z=zero_z,
            bc_anchor=bc_anchor, hour_film=hour_film, phys_extra=phys_extra,
        )
        g = 8 if w % 8 == 0 else 4
        self.gfs_stem = nn.Sequential(
            nn.Conv2d(self.gfs_in_ch, w, 3, padding=1, bias=False), nn.GroupNorm(g, w), nn.GELU(),
            FNOBlock2D(w, modes1=5, modes2=4, dropout=dropout * 0.5),
        )
        self.lift = nn.Sequential(nn.Conv2d(w + 37 + self.n_topo + self.hi_extra_ch, w, 1, bias=False), nn.GroupNorm(g, w), nn.GELU())
        self.cross_attn = GFS2WRFCrossAttention(high_ch=w, gfs_ch=w, d_attn=32, num_heads=4)
        self.fno1 = FNOBlock2D(w, 12, 8, dropout)
        self.t1 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.fno2 = FNOBlock2D(w, 12, 8, dropout)
        self.t2 = TemporalResBlock1D(w, k=5, dropout=dropout)
        self.fno3 = FNOBlock2D(w, 8, 6, dropout)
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
        z = self.cross_attn(self.lift(fused), f_low)
        z = self.fno1(z)
        z = self.t1(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.fno2(z)
        z = self.t2(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])
        z = self.fno3(z)
        z = self.t3(z.reshape(B, T, *z.shape[1:])).reshape(BT, *z.shape[1:])

        head_in = torch.cat([z, topo_b, oro_feats], dim=1)
        res = torch.cat([self.head_thermo(head_in), self.head_wind(head_in)], dim=1).permute(0, 2, 3, 1)
        y_f = self._apply_anchor(w_f, xt, h_f, res, g_f, t_f)
        return y_f.reshape(B, T, 70, 35, 4)


SEQ_CLASSES = {
    "sequnet": DirectResSeqUNetV8,
    "seqcnx": DirectResSeqCNXUNetV8,
    "seqaxial": DirectResSeqAxialV8,
    "seqfno": DirectResSeqFNOV8,
}


def split_contiguous_runs(times: Sequence[str], max_gap_h: int = 4) -> List[np.ndarray]:
    """Divide `times` ('YYYYMMDDHH') en tramos contiguos donde dt <= max_gap_h horas."""
    t = np.asarray(times).astype(str)
    if len(t) == 0:
        return []
    if len(t) == 1:
        return [np.array([0], dtype=np.int64)]
    hrs = pd.to_datetime(t, format="%Y%m%d%H").values.astype("datetime64[h]").astype(np.int64)
    breaks = np.where(np.diff(hrs) > max_gap_h)[0] + 1
    return [arr.astype(np.int64) for arr in np.split(np.arange(len(t)), breaks) if len(arr) > 0]


def _center_weights(length: int, min_w: float = 0.35) -> np.ndarray:
    """Pesos triangulares simétricos (máximo 1.0 en el centro, `min_w` en los bordes)."""
    if length <= 2:
        return np.ones(length, dtype=np.float32)
    pos = np.linspace(-1.0, 1.0, length, dtype=np.float32)
    return (1.0 - (1.0 - min_w) * np.abs(pos)).astype(np.float32)


def predict_seq_v8(
    model: nn.Module,
    Wn: np.ndarray,
    Mn: np.ndarray,
    Sn: np.ndarray,
    Gn: np.ndarray,
    Tn: np.ndarray,
    h_all: np.ndarray,
    times: Sequence[str],
    device: str,
    seq_len: int = 16,
    stride: int = 4,
    max_gap_h: int = 4,
    batch_seqs: int = 4,
) -> np.ndarray:
    """
    Predicción por ventanas deslizantes solapadas con ponderación central, respetando saltos temporales.
    Devuelve Y (N, 70, 35, 4) float32 con RH recortado a [0, 100].
    """
    model.eval()
    N = len(Wn)
    acc = np.zeros((N, 70, 35, 4), dtype=np.float64)
    wsum = np.zeros(N, dtype=np.float64)

    runs = split_contiguous_runs(times, max_gap_h=max_gap_h)
    fixed_windows: List[np.ndarray] = []
    short_runs: List[np.ndarray] = []

    for run in runs:
        L = len(run)
        if L <= seq_len:
            short_runs.append(run)
            continue
        starts = list(range(0, L - seq_len + 1, stride))
        if starts[-1] != L - seq_len:
            starts.append(L - seq_len)
        for st in starts:
            fixed_windows.append(run[st : st + seq_len])

    w_fixed = _center_weights(seq_len)

    with torch.no_grad():
        for i in range(0, len(fixed_windows), batch_seqs):
            batch_idx = np.stack(fixed_windows[i : i + batch_seqs], axis=0)
            xb = torch.tensor(Wn[batch_idx], dtype=torch.float32, device=device)
            mb = torch.tensor(Mn[batch_idx], dtype=torch.float32, device=device)
            sb = torch.tensor(Sn[batch_idx], dtype=torch.float32, device=device)
            gb = torch.tensor(Gn[batch_idx], dtype=torch.float32, device=device)
            tb = torch.tensor(Tn[batch_idx], dtype=torch.float32, device=device)
            hb = torch.tensor(h_all[batch_idx], dtype=torch.long, device=device)
            yb = model(xb, mb, sb, gb, tb, hb).cpu().numpy()
            for b_i, idxs in enumerate(batch_idx):
                acc[idxs] += yb[b_i] * w_fixed[:, None, None, None]
                wsum[idxs] += w_fixed

        for run in short_runs:
            xb = torch.tensor(Wn[run][None], dtype=torch.float32, device=device)
            mb = torch.tensor(Mn[run][None], dtype=torch.float32, device=device)
            sb = torch.tensor(Sn[run][None], dtype=torch.float32, device=device)
            gb = torch.tensor(Gn[run][None], dtype=torch.float32, device=device)
            tb = torch.tensor(Tn[run][None], dtype=torch.float32, device=device)
            hb = torch.tensor(h_all[run][None], dtype=torch.long, device=device)
            yb = model(xb, mb, sb, gb, tb, hb).cpu().numpy()[0]
            acc[run] += yb
            wsum[run] += 1.0

    pred = (acc / np.maximum(wsum[:, None, None, None], 1e-8)).astype(np.float32)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred
