"""Rolling validation and refit of a three-hour local-kernel / U-Net ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_submission import build_submission, check_submission_df
from cv import FOLDS, cv_media_ponderada, fold_masks
from local_kernel import predict_local, three_hour_fields
from metrics import clim_by_hour, hours_utc, kaggle_hour_mask, score_with_clim
from oof_io import load_oof, load_pred_test, save_oof
from paths import DATA_DIR

UNET = "unet-lagthree_hour-topox-wh-aa"
MIDNIGHT = "zeroz_hybrid"
CONVNEXT = "convnext-lagthree_hour-aa"


def aligned(artifacts, times):
    pred, saved_times = artifacts
    idx = pd.Index(saved_times).get_indexer(times)
    if (idx < 0).any():
        raise ValueError("Member predictions missing for required timestamps")
    return pred[idx]


def midnight_override(base, zero, times):
    prediction = base.copy()
    midnight = hours_utc(times) == 0
    prediction[midnight] = 0.95 * zero[midnight] + 0.05 * prediction[midnight]
    return prediction


def member_prediction(directory, member, seed, times, fold):
    if fold is None:
        artifacts = load_pred_test(member, seed, directory / "refit")
    else:
        artifacts = load_oof(member, seed, fold, directory / "oof")
    return aligned(artifacts, times)


def candidates(local, times, members, convnext_dir, synoptic, fold=None):
    unet = member_prediction(members / "unet-gpu", UNET, 42, times, fold)
    zero = member_prediction(members / "zero", MIDNIGHT, 42, times, fold)
    neural = unet
    if convnext_dir:
        convnext = member_prediction(convnext_dir, CONVNEXT, 203, times, fold)
        neural = 0.5 * (unet + convnext)
    base = 0.35 * local + 0.65 * neural
    predictions = {"local": local, "unet_zero": midnight_override(unet, zero, times),
                   "ensemble": midnight_override(base, zero, times)}
    if synoptic:
        mos = member_prediction(members / "mos", "mos-r256y128", 42, times, fold)
        eof = member_prediction(members / "eof", "eof-mlp-r256y128", 42, times, fold)
        predictions["synoptic"] = midnight_override(0.82 * base + 0.09 * mos + 0.09 * eof, zero, times)
    return predictions


def run(data_dir, members, out, seasonal=False, convnext_dir=None, calibrate=False, synoptic=False, cv_only=False):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir / "train.npz") as data:
        x, y, times = data["X"], data["Y"], data["times"]
    with np.load(data_dir / "static.npz") as data:
        static = dict(data)
    fields = three_hour_fields(x, times)
    scores = {}
    for fold in FOLDS:
        train, valid = fold_masks(times, fold)
        valid &= kaggle_hour_mask(times)
        tv = times[valid]
        local = predict_local(fields, y[train], times, train, valid, static, seasonal, calibrate)
        predictions = candidates(local, tv, members, convnext_dir, synoptic, fold.k)
        for name in ("ensemble", "synoptic"):
            if name in predictions:
                save_oof(predictions[name], tv, "local_" + name, 0, fold.k, out / "oof")
        clim = clim_by_hour(y[train], times[train])
        scores[fold.k] = {name: score_with_clim(p, y[valid], tv, clim) for name, p in predictions.items()}
        print(f"Fold {fold.k}", {k: round(v["score"], 5) for k, v in scores[fold.k].items()}, flush=True)

    cv = {name: cv_media_ponderada({k: v[name]["score"] for k, v in scores.items()}, require_all=True)
          for name in predictions}
    chosen = "ensemble"
    if synoptic and cv["synoptic"] - cv["ensemble"] >= 0.002:
        if all(f["synoptic"]["score"] > f["ensemble"]["score"] for f in scores.values()):
            chosen = "synoptic"
    recipe = {"selected": chosen, "solar_phase": seasonal, "calibrated_flow": calibrate, "convnext": bool(convnext_dir),
              "lags_hours": [-2, -1, 0], "eval_hours_utc": list(range(0, 24, 3))}
    (out / "cv_summary.json").write_text(json.dumps({"recipe": recipe, "cv": cv, "folds": scores}, indent=2),
                                         encoding="utf-8")
    if cv_only:
        return
    with np.load(data_dir / "test.npz") as data:
        test_times = data["times"]
        test_fields = three_hour_fields(data["X"], test_times)
    all_fields = [np.concatenate((a, b)) for a, b in zip(fields, test_fields)]
    all_times = np.concatenate((times, test_times))
    train = np.arange(len(all_times)) < len(times)
    target = ~train & kaggle_hour_mask(all_times)
    tv = all_times[target]
    local = predict_local(all_fields, y, all_times, train, target, static, seasonal, calibrate)
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    test_predictions = candidates(local, tv, members, convnext_dir, synoptic)
    for name in ("ensemble", "synoptic"):
        if name not in test_predictions:
            continue
        sub = build_submission(test_predictions[name], tv, sample)
        errors, warnings = check_submission_df(sub, sample)
        if errors:
            raise ValueError(errors)
        for warning in warnings:
            print(warning)
        output = out / f"sub_three_hour_{name}_cv{cv[name]:.4f}.csv"
        sub.to_csv(output, index=False)
        print(f"{name}: CV {cv[name]:.5f} -> {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--members", type=Path, required=True, help="Directory with unet-gpu/ and zero/ artifacts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seasonal", action="store_true", help="Use annual solar phase as a predictor")
    parser.add_argument("--calibrate-flow", action="store_true", help="Fit local GFS response matrices on training hours")
    parser.add_argument("--convnext-dir", type=Path, help="Add a three-hour ConvNeXt member (seed 203)")
    parser.add_argument("--synoptic", action="store_true", help="Compare the three-hour MOS/EOF blend on all folds")
    parser.add_argument("--cv-only", action="store_true", help="Evaluate folds without reading test or requiring refits")
    args = parser.parse_args()
    run(args.data_dir, args.members, args.out, args.seasonal, args.convnext_dir, args.calibrate_flow, args.synoptic,
        args.cv_only)

