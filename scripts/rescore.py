"""Score existing fold checkpoints again with another config's prediction settings.

    python scripts/rescore.py models/resnet18_tiles320x8_tta configs/resnet18_tiles320x8_k16_tta.yaml \
        --out models/resnet18_tiles320x8_k16_tta

Only the `predict` section of the config is used: the networks are the ones
the fold runs trained. Writes one `*_val.csv` per fold, in the same format as
`src.train`, so `scripts/oof.py` can pool them, and copies the checkpoints
with the new prediction settings so `src.predict` uses them too.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import TARGET, assign_folds, make_dataset, train_table
from src.evaluate import predict, rmse
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-score fold checkpoints with new prediction settings")
    ap.add_argument("models")
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    settings = load_config(a.config).get("predict", {})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ck in sorted(Path(a.models).glob("*_fold*_seed*.pt")):
        state = torch.load(ck, map_location="cpu", weights_only=False)
        state["config"]["predict"] = settings
        torch.save(state, out / ck.name)
        if state["fold"] == "all":
            continue
        model, cfg = load_checkpoint(out / ck.name)
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == int(state["fold"])]
        views = []
        for offset in settings.get("tile_offsets", [0]):
            ds = make_dataset(cfg, "train", va["image_id"], va[TARGET], tile_offset=offset,
                              tile_k=settings.get("tile_k"))
            dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"])
            views.append(predict(model, dl, cfg["train"]["amp"], settings.get("horizontal_flip_tta", False),
                                 settings.get("rotation_tta", False)))
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=np.mean(views, axis=0))
        res.to_csv(out / f"{ck.stem}_val.csv", index=False)
        ok = res["eval_ok"] == 1
        print(f"{ck.name}: validation RMSE {rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f}")


if __name__ == "__main__":
    main()
