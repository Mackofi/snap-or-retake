"""Pool the four validation folds and report the out-of-fold RMSE.

    python scripts/oof.py models/reference
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def fold_files(model_dir: Path) -> dict[int, Path]:
    files = sorted(model_dir.glob("*_val.csv"))
    by_fold = {}
    for path in files:
        match = re.search(r"_fold([0-3])_seed\d+_val\.csv$", path.name)
        if match:
            fold = int(match.group(1))
            if fold in by_fold:
                raise ValueError(f"{model_dir} has more than one validation file for fold {fold}")
            by_fold[fold] = path
    if set(by_fold) != set(range(4)):
        raise ValueError(f"{model_dir} has validation folds {sorted(by_fold)}; expected 0, 1, 2, 3")
    return by_fold


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate pooled out-of-fold RMSE")
    parser.add_argument("model_dirs", nargs="+",
                        help="one or more folders containing four *_val.csv files; "
                             "predictions are averaged when multiple folders are given")
    parser.add_argument("--weights", nargs="+", type=float,
                        help="optional non-negative model weights, in model_dirs order")
    args = parser.parse_args()

    if args.weights is None:
        weights = np.ones(len(args.model_dirs), dtype=np.float64)
    else:
        weights = np.asarray(args.weights, dtype=np.float64)
        if len(weights) != len(args.model_dirs):
            parser.error("--weights must provide one value per model directory")
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            parser.error("--weights must be finite, non-negative, and have a positive sum")
        weights /= weights.sum()

    try:
        by_dir = [fold_files(Path(model_dir)) for model_dir in args.model_dirs]
    except ValueError as exc:
        parser.error(str(exc))

    folds = []
    for k in range(4):
        fold = pd.read_csv(by_dir[0][k])
        required = {"image_id", "usability", "pred", "eval_ok"}
        missing = required - set(fold.columns)
        if missing:
            parser.error(f"{by_dir[0][k]} is missing required columns: {', '.join(sorted(missing))}")
        if fold["image_id"].duplicated().any():
            parser.error(f"{by_dir[0][k]} has duplicate image_id values")
        fold = fold.set_index("image_id")
        predictions = [fold["pred"].to_numpy()]
        for files in by_dir[1:]:
            other_path = files[k]
            other = pd.read_csv(other_path)
            missing = required - set(other.columns)
            if missing:
                parser.error(f"{other_path} is missing required columns: {', '.join(sorted(missing))}")
            if other["image_id"].duplicated().any():
                parser.error(f"{other_path} has duplicate image_id values")
            other = other.set_index("image_id").reindex(fold.index)
            if other["usability"].isna().any() or other["eval_ok"].isna().any():
                parser.error(f"{other_path} does not contain the same validation images as {by_dir[0][k]}")
            if not np.allclose(other["usability"], fold["usability"]) or not np.array_equal(
                    other["eval_ok"], fold["eval_ok"]):
                parser.error(f"{other_path} has different labels or eval_ok values from {by_dir[0][k]}")
            predictions.append(other["pred"].to_numpy())
        fold["pred"] = np.average(predictions, axis=0, weights=weights)
        fold = fold.loc[fold["eval_ok"] == 1]
        folds.append(fold)
        score = np.sqrt(((fold["pred"] - fold["usability"]) ** 2).mean())
        print(f"fold {k}: RMSE {score:.4f} on {len(fold)}")

    pooled = pd.concat(folds, ignore_index=True)
    rmse = np.sqrt(((pooled["pred"] - pooled["usability"]) ** 2).mean())
    if len(by_dir) > 1:
        blend_type = "weighted" if args.weights is not None else "equal-weight"
        suffix = f" ({blend_type} ensemble)"
    else:
        suffix = ""
    print(f"out-of-fold RMSE {rmse:.4f} on {len(pooled)} photographs{suffix}")


if __name__ == "__main__":
    main()