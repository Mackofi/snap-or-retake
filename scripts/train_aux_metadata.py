"""Train OCR usability with image-predictable metadata as auxiliary targets.

    python scripts/train_aux_metadata.py --fold 0
    python scripts/train_aux_metadata.py --fold all
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import TARGET, assign_folds, make_dataset, train_table, worker_init
from src.evaluate import predict, rmse
from src.loss import loss_fn
from src.model import build_model
from src.optim import lr_at, param_groups


class MetadataDataset(Dataset):
    def __init__(self, base: Dataset, rows: pd.DataFrame):
        self.base = base
        self.size = ((rows["size_pt"].to_numpy(dtype=np.float32) - 7.0) / 6.0)
        language_ids = rows["lang"].map({"en": 0, "hu": 1})
        if language_ids.isna().any():
            raise ValueError(f"unknown language labels: {rows.loc[language_ids.isna(), 'lang'].unique()}")
        self.language = language_ids.to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, target = self.base[index]
        return (
            image,
            target,
            torch.tensor(self.size[index], dtype=torch.float32),
            torch.tensor(self.language[index], dtype=torch.long),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    parser.add_argument("--config", default="configs/resnet18_512_aux_metadata.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default="models/resnet18_512_aux_metadata")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    train_cfg = cfg["train"]
    seed = cfg["seed"]
    hflip = cfg.get("predict", {}).get("horizontal_flip_tta", False)
    rotation = cfg.get("predict", {}).get("rotation_tta", False)

    tracking.start({**cfg, "fold": args.fold, "out": args.out},
                   f"resnet18_metadata512_fold{args.fold}_seed{seed}",
                   group=Path(args.out).name,
                   job_type="all" if args.fold == "all" else "fold")
    seed_everything(seed)

    table = train_table(cfg)
    table["fold"] = assign_folds(table, cfg["split"]["column"], cfg["split"]["n_folds"])
    if args.fold == "all":
        train_rows, valid_rows = table, table.iloc[:0]
    else:
        fold = int(args.fold)
        train_rows = table[table["fold"] != fold]
        valid_rows = table[table["fold"] == fold]
    print(f"{len(train_rows)} training photographs, {len(valid_rows)} validation")

    def base_dataset(rows, augment: bool):
        return make_dataset(
            cfg, "train", rows["image_id"], rows[TARGET], augment=augment
        )

    generator = torch.Generator().manual_seed(seed)
    train_ds = MetadataDataset(base_dataset(train_rows, True), train_rows)
    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"], shuffle=True, drop_last=True,
        num_workers=train_cfg["num_workers"], pin_memory=True, generator=generator,
        worker_init_fn=worker_init, persistent_workers=train_cfg["num_workers"] > 0,
    )
    valid_loader = None
    if len(valid_rows):
        valid_loader = DataLoader(
            base_dataset(valid_rows, False), batch_size=train_cfg["batch_size"],
            shuffle=False, num_workers=train_cfg["num_workers"], pin_memory=True,
            worker_init_fn=worker_init, persistent_workers=train_cfg["num_workers"] > 0,
        )

    model = build_model(cfg, prior=float(train_rows[TARGET].mean()))
    dev = device()
    model.to(dev)
    optimizer = torch.optim.AdamW(
        param_groups(model, train_cfg["weight_decay"], train_cfg["lr"],
                     train_cfg.get("backbone_lr", 1.0)),
        lr=train_cfg["lr"],
    )
    total_steps = train_cfg["epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_at(step, total_steps, train_cfg["warmup"])
    )
    size_weight = float(train_cfg["size_loss_weight"])
    language_weight = float(train_cfg["language_loss_weight"])
    log = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        start = time.time()
        primary_losses, total_losses = [], []
        for image, target, size, language in train_loader:
            image = image.to(dev, non_blocking=True)
            target = target.to(dev, non_blocking=True)
            size = size.to(dev, non_blocking=True)
            language = language.to(dev, non_blocking=True)
            with autocast(dev, train_cfg["amp"]):
                target_logit, size_pred, language_logit = model.forward_with_metadata(image)
            primary_loss = loss_fn(target_logit, target)
            size_loss = F.mse_loss(size_pred.float(), size)
            language_loss = F.cross_entropy(language_logit.float(), language)
            loss = primary_loss + size_weight * size_loss + language_weight * language_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            primary_losses.append(primary_loss.item())
            total_losses.append(loss.item())

        row = {
            "epoch": epoch,
            "train_rmse": math.sqrt(float(np.mean(primary_losses))),
            "train_total_loss": float(np.mean(total_losses)),
            "seconds": round(time.time() - start),
        }
        if valid_loader is not None:
            validation_pred = predict(model, valid_loader, train_cfg["amp"], hflip, rotation)
            row["val_rmse"] = rmse(valid_rows[TARGET].to_numpy(), validation_pred)
        log.append(row)
        tracking.log({**row, "lr": scheduler.get_last_lr()[0]})
        print("  " + "  ".join(
            f"{key} {value:.4f}" if isinstance(value, float) else f"{key} {value}"
            for key, value in row.items()
        ), flush=True)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    name = f"resnet18_metadata512_fold{args.fold}_seed{seed}"
    torch.save({"config": cfg, "state_dict": model.state_dict(), "fold": args.fold},
               output / f"{name}.pt")
    pd.DataFrame(log).to_csv(output / f"{name}_log.csv", index=False)
    summary = {}
    if valid_loader is not None:
        pred = predict(model, valid_loader, train_cfg["amp"], hflip, rotation)
        result = valid_rows[["image_id", TARGET, "eval_ok", "family"]].assign(pred=pred)
        result.to_csv(output / f"{name}_val.csv", index=False)
        eligible = result["eval_ok"] == 1
        summary = {
            "val_rmse_eval_ok": rmse(result.loc[eligible, TARGET], result.loc[eligible, "pred"]),
            "n_eval_ok": int(eligible.sum()),
        }
        print(f"validation RMSE {summary['val_rmse_eval_ok']:.5f} "
              f"on {summary['n_eval_ok']} eval_ok photographs")
    tracking.finish(summary)
    print(f"-> {output / (name + '.pt')}")


if __name__ == "__main__":
    main()
