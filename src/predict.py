"""Predict the test photographs and write a submission.

    python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
    python -m src.predict a.pt b.pt c.pt --out submissions/ensemble.csv

With several checkpoints the predictions are averaged. Every photograph is
predicted on its own; nothing about one test image influences another (rule
"one image in, one prediction out").

Optional non-negative --weights can set a fixed weighted average in checkpoint
order; when omitted, all checkpoints receive equal weight.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import TARGET, make_dataset, test_table
from src.evaluate import predict
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a submission from one or more checkpoints")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", default="submissions/reference.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    a = ap.parse_args()

    if a.weights is None:
        weights = np.ones(len(a.checkpoints), dtype=np.float64)
    else:
        weights = np.asarray(a.weights, dtype=np.float64)
        if len(weights) != len(a.checkpoints):
            ap.error("--weights must provide one value per checkpoint")
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            ap.error("--weights must be finite, non-negative, and have a positive sum")
    weights /= weights.sum()

    preds, sub = [], None
    for ck in a.checkpoints:
        model, cfg = load_checkpoint(ck)
        sub = test_table(cfg)
        horizontal_flip_tta = cfg.get("predict", {}).get("horizontal_flip_tta", False)
        rotation_tta = cfg.get("predict", {}).get("rotation_tta", False)
        views = []
        for offset in cfg.get("predict", {}).get("tile_offsets", [0]):
            ds = make_dataset(cfg, "test", sub["image_id"], tile_offset=offset,
                              tile_k=cfg.get("predict", {}).get("tile_k"))
            missing = [p for p in ds.paths if not p.exists()]
            if missing:
                raise SystemExit(f"{len(missing)} test photographs are missing; "
                                 f"check data/raw/test and run python -m src.prepare")
            batch_size = cfg["train"]["batch_size"] if cfg["data"].get("tiles") else a.batch_size
            dl = DataLoader(ds, batch_size=batch_size, num_workers=a.workers)
            views.append(predict(model, dl, cfg["train"]["amp"], horizontal_flip_tta, rotation_tta))
        preds.append(np.mean(views, axis=0))
        print(f"{ck}: mean {preds[-1].mean():.4f}, sd {preds[-1].std():.4f}")

    sub[TARGET] = np.clip(np.average(preds, axis=0, weights=weights), 0, 1).round(5)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"{len(sub)} rows -> {out}")


if __name__ == "__main__":
    main()
