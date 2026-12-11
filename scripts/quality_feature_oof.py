"""Evaluate OCR-free image-quality features on the repository's group-strict folds.

    python scripts/quality_feature_oof.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data import TARGET, assign_folds, train_table


def _region_features(gray: np.ndarray, prefix: str) -> dict[str, float]:
    gray_f = gray.astype(np.float32)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    hp = gray_f - cv2.GaussianBlur(gray_f, (0, 0), 2.0)
    edges = cv2.Canny(gray, 80, 160)
    return {
        f"{prefix}_mean": float(gray_f.mean()),
        f"{prefix}_std": float(gray_f.std()),
        f"{prefix}_dark": float((gray < 64).mean()),
        f"{prefix}_bright": float((gray > 240).mean()),
        f"{prefix}_lap_logvar": float(np.log1p(lap.var())),
        f"{prefix}_lap_abs": float(np.abs(lap).mean()),
        f"{prefix}_grad_mean": float(grad.mean()),
        f"{prefix}_grad_p90": float(np.percentile(grad, 90)),
        f"{prefix}_edge_frac": float((edges > 0).mean()),
        f"{prefix}_hp_abs": float(np.abs(hp).mean()),
    }


def quality_features(path: Path) -> dict[str, float]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"could not read image: {path}")
    height, width = image.shape
    scale = min(1.0, 1024 / max(height, width))
    if scale < 1:
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    features = {
        "pixels_mp": height * width / 1e6,
        "aspect": max(height, width) / min(height, width),
    }
    features.update(_region_features(image, "global"))

    cell_features: dict[str, list[float]] = {}
    rows, cols = np.array_split(np.arange(image.shape[0]), 4), np.array_split(
        np.arange(image.shape[1]), 4
    )
    for row_index, row in enumerate(rows):
        for col_index, col in enumerate(cols):
            cell = image[row[0]:row[-1] + 1, col[0]:col[-1] + 1]
            values = _region_features(cell, "cell")
            for name, value in values.items():
                feature = name.removeprefix("cell_")
                cell_features.setdefault(feature, []).append(value)
                features[f"r{row_index}c{col_index}_{feature}"] = value

    for name, values in cell_features.items():
        features.update({
            f"cells_{name}_mean": float(np.mean(values)),
            f"cells_{name}_std": float(np.std(values)),
            f"cells_{name}_min": float(np.min(values)),
            f"cells_{name}_q25": float(np.percentile(values, 25)),
            f"cells_{name}_median": float(np.median(values)),
            f"cells_{name}_q75": float(np.percentile(values, 75)),
            f"cells_{name}_max": float(np.max(values)),
        })
    return features


def load_selected_oof(root: Path) -> pd.DataFrame:
    model_dirs = (
        "resnet18_768_tta",
        "resnet18_512_trunk_frozen_d4_tta",
        "resnet34_512_tta",
        "resnet18_tiles320x8_tta",
    )
    predictions = []
    for model_dir in model_dirs:
        files = sorted((root / "models" / model_dir).glob("*_val.csv"))
        if len(files) != 4:
            raise ValueError(f"{model_dir} has {len(files)} validation files; expected four")
        model = pd.concat([pd.read_csv(path)[["image_id", "pred"]] for path in files],
                          ignore_index=True)
        if model["image_id"].duplicated().any():
            raise ValueError(f"{model_dir} has duplicate OOF image IDs")
        predictions.append(model.rename(columns={"pred": model_dir}))
    combined = predictions[0]
    for model in predictions[1:]:
        combined = combined.merge(model, on="image_id", validate="one_to_one")
    combined["cnn_pred"] = combined[list(model_dirs)].mean(axis=1)
    return combined[["image_id", "cnn_pred"]]


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y - pred))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default="models/quality_feature_oof")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(args.config) if args.config else load_config()
    data_root = Path(cfg["data"]["raw"])
    table = train_table(cfg)
    table["fold"] = assign_folds(table, cfg["split"]["column"], cfg["split"]["n_folds"])

    rows = []
    for index, image_id in enumerate(table["image_id"], start=1):
        features = quality_features(data_root / "train" / f"{image_id}.jpg")
        rows.append({"image_id": image_id, **features})
        if index % 250 == 0:
            print(f"extracted {index}/{len(table)}", flush=True)
    feature_table = pd.DataFrame(rows)
    feature_columns = [column for column in feature_table if column != "image_id"]
    table = table.merge(feature_table, on="image_id", validate="one_to_one")
    cnn = load_selected_oof(root)
    table = table.merge(cnn, on="image_id", validate="one_to_one")

    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400, max_features=0.7, min_samples_leaf=8,
            n_jobs=4, random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=160, max_leaf_nodes=7,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42,
        ),
    }
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    for name, estimator in models.items():
        pred = np.full(len(table), np.nan, dtype=np.float64)
        for fold in range(cfg["split"]["n_folds"]):
            train_mask = table["fold"].to_numpy() != fold
            valid_mask = ~train_mask
            estimator.fit(table.loc[train_mask, feature_columns], table.loc[train_mask, TARGET])
            pred[valid_mask] = np.clip(
                estimator.predict(table.loc[valid_mask, feature_columns]), 0, 1
            )

        result = table[["image_id", TARGET, "eval_ok", "family", "fold", "cnn_pred"]].copy()
        result["pred"] = pred
        result.to_csv(output / f"{name}_oof.csv", index=False)
        valid = result["eval_ok"].to_numpy() == 1
        y = result.loc[valid, TARGET].to_numpy()
        feature_pred = result.loc[valid, "pred"].to_numpy()
        cnn_pred = result.loc[valid, "cnn_pred"].to_numpy()
        feature_error = feature_pred - y
        cnn_error = cnn_pred - y
        print(
            f"{name}: OOF RMSE {rmse(y, feature_pred):.5f}; "
            f"fixed 80/20 CNN/feature blend "
            f"{rmse(y, 0.8 * cnn_pred + 0.2 * feature_pred):.5f}; "
            f"error correlation {np.corrcoef(feature_error, cnn_error)[0, 1]:.3f}"
        )
        for fold in range(cfg["split"]["n_folds"]):
            subset = result[(result["fold"] == fold) & (result["eval_ok"] == 1)]
            print(f"  fold {fold}: RMSE {rmse(subset[TARGET].to_numpy(), subset['pred'].to_numpy()):.5f}")
        print("  family RMSE:")
        for family, subset in result[result["eval_ok"] == 1].groupby("family"):
            print(
                f"    {family}: "
                f"{rmse(subset[TARGET].to_numpy(), subset['pred'].to_numpy()):.5f}"
            )


if __name__ == "__main__":
    main()
