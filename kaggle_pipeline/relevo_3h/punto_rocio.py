import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cv import FOLDS, cv_media_ponderada, fold_masks
from metrics import clim_by_hour, hours_utc, kaggle_hour_mask, score_with_clim
from local_kernel import predict_local, three_hour_fields
from oof_io import load_oof, save_oof
from paths import DATA_DIR
from run_local_kernel import aligned
from train_v3 import compute_dewpoint_c

out = Path(os.environ["PASSWORD_VALIDATION_EXPORT"])
base_dir = Path(os.environ["PASSWORD_VALIDATION_EXPORT"]).parent / "experimento-kernel-local/final"
with np.load(DATA_DIR / "train.npz") as data:
    x, y, times = data["X"], data["Y"], data["times"]
with np.load(DATA_DIR / "static.npz") as data:
    static = dict(data)

kelvin = 273.15
# Encode dew point in the local kernel's first channel using a +50 C offset.
x[..., 0] = compute_dewpoint_c(x[..., 1], x[..., 0]) + 50.0
fields = three_hour_fields(x, times)
results = {}
rows = []
for fold in FOLDS:
    train, val = fold_masks(times, fold)
    val &= kaggle_hour_mask(times)
    tv = times[val]
    targets = y[train]
    targets[..., 0] = compute_dewpoint_c(targets[..., 1], targets[..., 0]) + 50.0
    local = predict_local(fields, targets, times, train, val, static)
    base = aligned(load_oof("local_synoptic", 0, fold.k, base_dir / "oof"), tv)
    dew_c = local[..., 0] - 50.0
    tmp_c = base[..., 1] - kelvin
    magnus = lambda tc: 17.625 * tc / (243.04 + tc)
    rh = (100.0 * np.exp(np.minimum(magnus(dew_c) - magnus(tmp_c), 0.0))).astype(np.float32)
    mixed = base.copy()
    mask = hours_utc(tv) != 0
    mixed[mask, ..., 0] = 0.80 * base[mask, ..., 0] + 0.20 * rh[mask]
    clim = clim_by_hour(y[train], times[train])
    results[fold.k] = {}
    for name, forecast in (("ensamble_anterior", base), ("mezcla_punto_rocio", mixed)):
        res = score_with_clim(forecast, y[val], tv, clim)
        results[fold.k][name] = res
        rows.append({"fold": fold.k, "modelo": name, "rh_rmse": res["rmse"]["RH"],
                     "rh_skill": res["skill"]["RH"], "score_4_variables": res["score"]})
    save_oof(mixed, tv, "mezcla_punto_rocio", 0, fold.k, out / "oof")
    print(fold.k, {m: (round(r["score"],5), round(r["skill"]["RH"],5)) for m,r in results[fold.k].items()}, flush=True)
for name in results[1]:
    score = cv_media_ponderada({k:r[name]["score"] for k,r in results.items()}, require_all=True)
    rh_skill = cv_media_ponderada({k:r[name]["skill"]["RH"] for k,r in results.items()}, require_all=True)
    rows.append({"fold":"ponderado","modelo":name,"rh_skill":rh_skill,"score_4_variables":score})
pd.DataFrame(rows).to_csv(out/"prueba_punto_rocio.csv",index=False,float_format="%.6f",encoding="utf-8-sig")
print(json.dumps(rows[-2:]))
