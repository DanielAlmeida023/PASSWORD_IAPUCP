import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cv import FOLDS, cv_media_ponderada, fold_masks
from metrics import KAGGLE_HOURS, VARS, clim_by_hour, hours_utc, kaggle_hour_mask, score_with_clim
from oof_io import load_oof
from paths import DATA_DIR
from run_local_kernel import aligned

base_dir = Path(os.environ["PASSWORD_VALIDATION_EXPORT"]).parent / "experimento-kernel-local/final"
out = Path(os.environ["PASSWORD_VALIDATION_EXPORT"])
member = "unet-lagthree_hour-topox-wh-aa-px"
report = []
regions = []
detailed = []
scores = {}
with np.load(DATA_DIR / "train.npz") as data:
    times, truth = data["times"], data["Y"]
with np.load(DATA_DIR / "static.npz") as static:
    dem = static["dem"]
    latitudes, longitudes = static["wrf_lats"], static["wrf_lons"]
    rows, cols = np.indices(dem.shape)
    lower, upper = np.quantile(dem, [1 / 3, 2 / 3])
    region_masks = {
        "tercio_bajo": dem <= lower,
        "tercio_medio": (dem > lower) & (dem <= upper),
        "tercio_alto": dem > upper,
    }

for fold in FOLDS:
    train, val = fold_masks(times, fold)
    val &= kaggle_hour_mask(times)
    t = times[val]
    h = hours_utc(t)
    actual = truth[val]
    new = aligned(load_oof(member, 203, fold.k, out / "oof"), t)
    baseline = aligned(load_oof("local_synoptic", 0, fold.k, base_dir / "oof"), t)
    hybrid = baseline.copy()
    hybrid[h != 0, ..., 0] = 0.8 * baseline[h != 0, ..., 0] + 0.2 * new[h != 0, ..., 0]
    predictions = {"unet_nuevo": new, "ensamble_anterior": baseline, "mezcla_rh_20_pct": hybrid}
    clim = clim_by_hour(truth[train], times[train])
    scores[fold.k] = {name: score_with_clim(pred, actual, t, clim) for name, pred in predictions.items()}
    print(fold.k, t[0], t[-1], len(t), {name: round(res["score"], 5) for name, res in scores[fold.k].items()}, flush=True)

    for name, pred in predictions.items():
        for hour, subset in [("todas", np.ones(len(t), dtype=bool))] + [(str(k).zfill(2), h == k) for k in KAGGLE_HOURS]:
            metric = score_with_clim(pred[subset], actual[subset], t[subset], clim)
            for variable in VARS:
                report.append({
                    "fold": fold.k, "inicio_utc": min(t[subset]), "fin_utc": max(t[subset]),
                    "modelo": name, "hora_utc": hour, "variable": variable, "horas_evaluadas": metric["n_eval"],
                    "rmse": metric["rmse"][variable], "rmse_climatologia": metric["rmse_clim"][variable],
                    "skill_variable": metric["skill"][variable], "score_4_variables": metric["score"],
                })
            if hour == "todas":
                continue
            for region, mask in region_masks.items():
                truth_region = actual[subset][:, mask]
                pred_region = pred[subset][:, mask]
                metric = score_with_clim(pred_region, truth_region, t[subset], clim[:, mask])
                for variable in VARS:
                    regions.append({
                        "fold": fold.k, "modelo": name, "hora_utc": hour, "tercio_altitud": region,
                        "variable": variable, "celdas": int(mask.sum()), "horas_evaluadas": metric["n_eval"],
                        "rmse": metric["rmse"][variable], "skill_variable": metric["skill"][variable],
                    })

    n_cells = dem.size
    utc = pd.to_datetime(t, format="%Y%m%d%H").strftime("%Y-%m-%dT%H:%M:%SZ")
    columns = {
        "fold": fold.k, "fecha_utc": np.repeat(utc, n_cells), "fila": np.tile(rows.ravel(), len(t)),
        "columna": np.tile(cols.ravel(), len(t)), "latitud": np.tile(latitudes[rows].ravel(), len(t)),
        "longitud": np.tile(longitudes[cols].ravel(), len(t)), "altitud_m": np.tile(dem.ravel(), len(t)),
    }
    for i, variable in enumerate(VARS):
        columns[f"{variable}_observado"] = actual[..., i].ravel()
        columns[f"{variable}_unet_nuevo"] = new[..., i].ravel()
        columns[f"{variable}_ensamble_anterior"] = baseline[..., i].ravel()
    columns["RH_mezcla_20_pct"] = hybrid[..., 0].ravel()
    detailed.append(pd.DataFrame(columns))

def weighed(model, metric, variable=None):
    vals = {}
    for fold, result in scores.items():
        value = result[model][metric]
        vals[fold] = value[variable] if variable is not None else value
    return cv_media_ponderada(vals, require_all=True)

ranking = {name: weighed(name, "score") for name in predictions}
skills = {name: {var: weighed(name, "skill", var) for var in VARS} for name in predictions}
for model in predictions:
    for variable in VARS:
        report.append({
            "fold": "ponderado", "modelo": model, "hora_utc": "todas", "variable": variable,
            "skill_variable": skills[model][variable], "score_4_variables": ranking[model],
        })

dataframe = pd.concat(detailed, ignore_index=True)
assert len(dataframe) == 859950
assert not dataframe.duplicated(["fecha_utc", "fila", "columna"]).any()
assert not dataframe.isna().any().any()
assert all(np.isfinite(frame).all().all() for frame in [dataframe.select_dtypes(include="number")])
for key, frame in [
    ("resultados_validacion", pd.DataFrame(report)),
    ("resultados_por_altitud", pd.DataFrame(regions)),
    ("predicciones_validacion", dataframe),
]:
    temp = out / f"{key}.csv.tmp"
    frame.to_csv(temp, index=False, encoding="utf-8-sig", float_format="%.6f")
    temp.replace(out / f"{key}.csv")

summary = {
    "git_commit": "982465b9b2b66daf2883ca9c3136b4c87f4e43bd",
    "cv_ponderada": ranking, "skill_ponderada": skills, "evaluacion_por_fold": scores,
    "referencia_historica_sin_predicciones_de_validacion": {"modelo": "vn22_eof_z0h", "cv": 0.4221, "leaderboard_publico": 0.51042},
    "n_predicciones_espaciotemporales": len(dataframe),
    "receta": {
        "lag_horas": [-2, -1, 0],
        "unet": {"seed": 203, "scheduling_epochs": 24, "stop_epoch": 12, "select_on_val": False, "batch_size": 32,
                 "flags": ["--adaptive-anchor", "--phys-extra", "--topo-extra", "--wind-head"]},
        "mezcla_rh_20_pct": "80% ensamble anterior + 20% U-Net nuevo solo para RH de 03 a 21 UTC",
        "unidades": {"RH": "%", "T": "K", "U": "m/s", "V": "m/s"},
    },
}
(out / "comparacion_validacion.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"cv": ranking, "skill": skills, "filas": len(dataframe)}))
