"""Downscale the current GFS field using local weather analogues and hourly bias maps."""

import numpy as np
import pandas as pd
from scipy.linalg import solve


def three_hour_fields(x, times):
    """Current state and two hourly changes. Missing observations use the current GFS."""
    stamps = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H")
    if stamps.has_duplicates:
        raise ValueError("Duplicate GFS timestamps")
    current = np.arange(len(x))
    previous = []
    for lag in (1, 2):
        idx = stamps.get_indexer(stamps - pd.Timedelta(hours=lag))
        previous.append(x[np.where(idx >= 0, idx, current)])
    return x, x - previous[0], x - previous[1]


def grid_index(coords, source):
    return (coords - source[0]) / (source[-1] - source[0]) * (len(source) - 1)


def interpolate_gfs(x, rows, cols):
    """Bilinear interpolation from GFS coordinates to WRF coordinates."""
    r, c = np.meshgrid(rows, cols, indexing="ij")
    ri, ci = np.floor(r).astype(int), np.floor(c).astype(int)
    ri = np.clip(ri, 0, x.shape[1] - 2)
    ci = np.clip(ci, 0, x.shape[2] - 2)
    dr, dc = np.clip(r - ri, 0, 1), np.clip(c - ci, 0, 1)
    out = np.zeros((len(x), *r.shape, x.shape[-1]), dtype=np.float32)
    for i, wr in enumerate((1 - dr, dr)):
        for j, wc in enumerate((1 - dc, dc)):
            out += x[:, ri + i, ci + j] * (wr * wc).astype(np.float32)[..., None]
    return out


def hourly_anomalies(values, hours, train):
    means = np.stack([values[train & (hours == h)].mean(axis=0) for h in range(24)])
    return values - means[hours], means


def calibrate_anchor(anchor, y_train, train, hours):
    """Learn each pixel's response to local humidity, temperature and wind by UTC hour."""
    calibrated = anchor.copy()
    identity = np.eye(4, dtype=np.float32)
    for h in range(24):
        source = hours[train] == h
        use = hours == h
        inputs = anchor[train & use]
        center = inputs.mean(axis=0)
        scale = inputs.std(axis=0).clip(0.1)
        x = (inputs - center) / scale
        residual = y_train[source] - inputs
        residual -= residual.mean(axis=0)
        # Regularize towards the original GFS response with 20 equivalent samples.
        gram = np.einsum("nhwi,nhwj->hwij", x, x) + 20.0 * identity
        cross = np.einsum("nhwi,nhwj->hwij", x, residual)
        slopes = np.linalg.solve(gram, cross)
        calibrated[use] += np.einsum("nhwi,hwij->nhwj", (anchor[use] - center) / scale, slopes)
    return calibrated


def normalize_fields(fields, hours, train):
    normalized = []
    for field in fields:
        anomalies, _ = hourly_anomalies(field, hours, train)
        scale = anomalies[train].std(axis=0).clip(0.05)
        anomalies /= scale
        normalized.append(anomalies)
    return normalized


def spatial_kernel(fields, train, combined, weights):
    """Weighted inner product and radial similarity from fold-normalized weather fields."""
    total = None
    for field, time_weight in zip(fields, (0.75, 0.10, 0.15)):
        features = (field * weights).reshape(len(field), -1)
        basis = features[train]
        query = features[combined]
        dot = query @ basis.T
        query_norm = np.square(query).sum(axis=1)
        basis_norm = np.square(basis).sum(axis=1)
        distance = np.maximum(query_norm[:, None] + basis_norm - 2 * dot, 0)
        kernel = 0.5 * dot + np.exp(-0.5 * distance)
        if total is None:
            total = time_weight * kernel
        else:
            total += time_weight * kernel
    return total


def seasonal_similarity(times, train, combined):
    # Annual insolation and a three-week delayed response of the surface.
    dates = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H")
    phase = 2 * np.pi * (dates.dayofyear.to_numpy() - 172) / 365.25
    features = np.column_stack((np.cos(phase), np.cos(phase - 2 * np.pi * 21 / 365.25)))
    features = (features - features[train].mean(axis=0)) / features[train].std(axis=0).clip(0.20)
    return (0.20 * features[combined] @ features[train].T).astype(np.float32)


def predict_local(fields, y_train, times, train, eval_mask, static, seasonal=False, calibrate=False):
    """Fit on train only and predict eval_mask in its original timestamp order."""
    hours = np.array([int(str(t)[-2:]) for t in times])
    row = grid_index(static["wrf_lats"], static["gfs_lats"])
    col = grid_index(static["wrf_lons"], static["gfs_lons"])
    anchor = interpolate_gfs(fields[0], row, col)
    if calibrate:
        anchor = calibrate_anchor(anchor, y_train, train, hours)
    residual = y_train - anchor[train]
    anomalies, bias = hourly_anomalies(residual, hours[train], np.ones(len(residual), bool))
    pred = anchor[eval_mask] + bias[hours[eval_mask]]
    grid_r, grid_c = np.indices(fields[0].shape[1:3])
    # Regions use overlapping GFS neighbourhoods. Each WRF pixel has its own target.
    combined = train | eval_mask
    source_hours = hours[train]
    train_pos = np.flatnonzero(train[combined])
    query_pos = np.flatnonzero(eval_mask[combined])
    seasonal_kernel = seasonal_similarity(times, train, combined) if seasonal else None
    normalized = normalize_fields(fields, hours, train)
    for rr in np.array_split(np.arange(len(row)), 4):
        for cc in np.array_split(np.arange(len(col)), 2):
            dist2 = (grid_r - row[rr].mean()) ** 2 + (grid_c - col[cc].mean()) ** 2
            proximity = np.exp(-dist2 / 6)
            spatial = 0.75 * proximity / proximity.sum() + 0.25 / dist2.size
            weights = np.sqrt(spatial / 4)[..., None].astype(np.float32)
            kernel = spatial_kernel(normalized, train, combined, weights)
            if seasonal_kernel is not None:
                kernel += seasonal_kernel
            region = np.s_[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
            for h in np.unique(hours[eval_mask]):
                # Midnight initializes WRF. Keep its residuals separate from later hours.
                diff = np.abs(source_hours - h)
                dist_h = np.minimum(diff, 24 - diff)
                use = (dist_h <= 2) & ((source_hours == 0) == (h == 0))
                ids = np.flatnonzero(use)
                targets = anomalies[(ids, *region)].reshape(len(ids), -1)
                gram = kernel[np.ix_(train_pos[ids], ids)].copy()
                hour_weight = np.exp(-0.5 * (dist_h[ids] / 1.25) ** 2)
                gram.flat[::len(ids) + 1] += 0.65 / hour_weight
                query = np.flatnonzero(hours[eval_mask] == h)
                cross = kernel[np.ix_(query_pos[query], ids)]
                weights = solve(gram, cross.T, assume_a="pos", check_finite=False).T
                shape = (len(query), len(rr), len(cc), pred.shape[-1])
                pred[(query, *region)] += (weights @ targets).reshape(shape)
    pred[..., 0] = pred[..., 0].clip(0, 100)
    return pred

