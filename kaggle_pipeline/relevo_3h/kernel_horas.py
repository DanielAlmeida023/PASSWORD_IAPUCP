"""Validation of a three-hour downscaler using similarities between weather fields and UTC hours."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cv import FOLDS, cv_media_ponderada, fold_masks
from local_kernel import grid_index, hourly_anomalies, interpolate_gfs, normalize_fields, three_hour_fields
from metrics import clim_by_hour, hours_utc, kaggle_hour_mask, score_with_clim
from oof_io import load_oof, save_oof
from paths import DATA_DIR
from run_local_kernel import aligned

out = Path(os.environ["PASSWORD_VALIDATION_EXPORT"])
base_dir = out.parent / "experimento-kernel-local/final/oof"

def forecast(x, y, t, train, val, st):
    hours = hours_utc(t)
    inc = train | val
    full_h, ht = hours[inc], hours[train]
    ti, qi = np.flatnonzero(train[inc]), np.flatnonzero(val[inc])
    row = grid_index(st["wrf_lats"], st["gfs_lats"])
    col = grid_index(st["wrf_lons"], st["gfs_lons"])
    anchor = interpolate_gfs(x, row, col)
    residual, bias = hourly_anomalies(y - anchor[train], ht, np.ones(len(y), bool))
    prediction = anchor[val] + bias[hours[val]]
    fields = normalize_fields(three_hour_fields(x,t),hours,train)
    # A shared weather component, plus two periodic scales for diurnal interactions.
    phase = 1.0 - np.cos((full_h[:,None] - ht) * (2*np.pi/24))
    clock = (0.25 + 0.40*np.exp(-phase/0.45) + 0.35*np.exp(-phase/0.065)).astype("f")
    clock *= ((full_h[:,None] == 0) == (ht[None,:] == 0))
    r,c = np.indices(x.shape[1:3])
    for rr in np.array_split(np.arange(len(row)),3):
        for cc in np.array_split(np.arange(len(col)),2):
            dist = (r-row[rr].mean())**2 + (c-col[cc].mean())**2
            spatial = np.exp(-dist/10)
            spatial = np.sqrt((0.65*spatial/spatial.sum()+0.35/spatial.size)/4).astype("f")
            kernel = np.zeros(clock.shape,dtype="f")
            for field, weight in zip(fields,(0.76,0.08,0.16)):
                features = (field[inc]*spatial[...,None]).reshape(len(full_h),-1)
                # Shrink highly redundant synoptic directions using training covariance alone.
                covariance = features[ti].T @ features[ti] / len(ti)
                eigen, vectors = np.linalg.eigh(covariance)
                transform = vectors * (np.maximum(eigen,0) + 0.004)**(-0.22)
                z = features @ transform
                z /= np.sqrt(np.square(z[ti]).sum(axis=1).mean())
                norm = (z*z).sum(axis=1)
                prod = z @ z[ti].T
                distance = np.maximum(norm[:,None]+norm[ti]-2*prod,0)
                kernel += weight*(0.55*prod + np.exp(-0.55*distance))
            kernel *= clock
            gram = kernel[ti].copy()
            gram.flat[::len(ti)+1] += 0.35
            influence = solve(gram,kernel[qi].T,assume_a="pos",check_finite=False).T
            region = np.s_[rr[0]:rr[-1]+1,cc[0]:cc[-1]+1]
            target=residual[(slice(None),*region)].reshape(len(ti),-1)
            prediction[(slice(None),*region)]+=(influence @ target).reshape(len(qi),len(rr),len(cc),4)
    prediction[...,0] = prediction[...,0].clip(0,100)
    return prediction

if __name__ == "__main__":
    with np.load(DATA_DIR/"train.npz") as data:
        x,y,t=data["X"],data["Y"],data["times"]
    with np.load(DATA_DIR/"static.npz") as st:
        static=dict(st)
    results={}
    for fold in FOLDS:
        train,val=fold_masks(t,fold)
        val &= kaggle_hour_mask(t)
        model=forecast(x,y[train],t,train,val,static)
        save_oof(model,t[val],"kernel_horas",0,fold.k,out/"oof")
        base=aligned(load_oof("local_synoptic",0,fold.k,base_dir),t[val])
        mix=base.copy()
        mask=hours_utc(t[val])!=0
        mix[mask]=0.75*base[mask]+0.25*model[mask]
        clim=clim_by_hour(y[train],t[train])
        results[fold.k]={name:score_with_clim(p,y[val],t[val],clim) for name,p in (("kernel",model),("mezcla",mix))}
        print(fold.k,{name:round(v["score"],6) for name,v in results[fold.k].items()},flush=True)
    cv={name:cv_media_ponderada({k:v[name]["score"] for k,v in results.items()}, require_all=True) for name in results[1]}
    (out/"kernel_horas_cv.json").write_text(json.dumps({"folds":results,"cv":cv},indent=2))
    print(cv)
