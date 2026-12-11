"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config and fixes the random seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader, and the RMSE
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import TARGET, Photos, assign_folds, cache_path, make_dataset, train_table, worker_init
from src.evaluate import predict, rmse
from src.loss import loss_fn, within_page_rank_loss
from src.model import build_model
from src.optim import lr_at, param_groups


def pixel_stats(ds: Photos, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


class PageAwareDataset(Dataset):
    """Add training-only page IDs for the optional within-page ranking loss."""

    def __init__(self, base: Dataset, page_ids):
        self.base = base
        self.page_ids = list(page_ids)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, target = self.base[index]
        return image, target, torch.tensor(self.page_ids[index], dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the reference model")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed exists only to measure how much the score moves
    # between seeds (a rerun with another seed is not an experiment step).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    d, t = cfg["data"], cfg["train"]
    horizontal_flip_tta = cfg.get("predict", {}).get("horizontal_flip_tta", False)
    rotation_tta = cfg.get("predict", {}).get("rotation_tta", False)
    tile_offsets = cfg.get("predict", {}).get("tile_offsets", [0])
    tile_k = cfg.get("predict", {}).get("tile_k")
    pairwise_weight = float(t.get("pairwise_weight", 0.0))
    pairwise_min_gap = float(t.get("pairwise_min_gap", 0.03))
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    name = f"{cfg['model'].get('name', 'smallcnn')}_{d['image_size']}_fold{a.fold}_seed{cfg['seed']}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    tracking.start({**cfg, "fold": a.fold, "out": a.out}, name, group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds. Every unit of `group_strict` lands whole in one fold, so no
    # page and no layout is on both sides of the split. The assignment is
    # deterministic: the same train.csv gives the same folds on every machine,
    # which is what makes fold scores comparable between your runs.
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if a.fold == "all":
        tr, va = df, df.iloc[:0]                    # everything trains, nothing validates
    else:
        k = int(a.fold)
        tr, va = df[df["fold"] != k], df[df["fold"] == k]
    print(f"{name}: {len(tr)} training photographs, {len(va)} validation")

    # --- 3. Data loaders. They read the 1024 px copies written by prepare.py
    # (run it first) and letterbox them to image_size grey squares. Only the
    # training loader augments and shuffles; it also drops the last, smaller
    # batch, so that every step's gradient is averaged over the same number of
    # photographs. The generator seeds the shuffling, worker_init the
    # augmentation in each worker process.
    def loader(rows, augment, tile_offset=0, tile_k=None, include_page_ids=False):
        ds = make_dataset(cfg, "train", rows["image_id"], rows[TARGET], augment=augment,
                          tile_offset=tile_offset, tile_k=tile_k)
        if include_page_ids:
            ds = PageAwareDataset(ds, rows["page_id"])
        g = torch.Generator().manual_seed(cfg["seed"])
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=augment, drop_last=augment,
                          num_workers=t["num_workers"], pin_memory=True, generator=g,
                          worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)

    train_dl = loader(tr, augment=True, include_page_ids=pairwise_weight > 0)
    # Tile models may be model on several grids; the per-epoch curve uses the first only.
    val_dls = [loader(va, False, o, tile_k) for o in tile_offsets] if len(va) else []
    val_dl = val_dls[0] if val_dls else None

    # --- 4. The network. `prior` sets the output bias so that the untrained
    # network already predicts the training mean. The input statistics are
    # measured on the training photographs of this run only (never on the
    # validation fold) and stored inside the model, so they travel with the
    # checkpoint and predict.py applies exactly the same standardisation.
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if hasattr(model, "in_mean"):               # a pretrained network brings its own statistics
        mean, std = pixel_stats(Photos([cache_path(cfg, "train", i) for i in tr["image_id"]],
                                    size=d["image_size"], color=d.get("color", False)))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    model.to(dev)

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; the
    # scheduler is stepped after every batch, so `total` counts batches.
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], t["lr"], t.get("backbone_lr", 1.0)),
                            lr=t["lr"])

    total = t["epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))

    log = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()                               # BatchNorm uses batch statistics
        start, primary_losses, rank_losses = time.time(), [], []
        for batch in train_dl:
            if pairwise_weight > 0:
                x, y, page_ids = batch
                page_ids = page_ids.to(dev, non_blocking=True)
            else:
                x, y = batch
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            # The forward pass in bfloat16 where the GPU supports it (faster,
            # half the memory); the loss in full precision.
            with autocast(dev, t["amp"]):
                logit = model(x)
            # MSE on the sigmoid of the logit (src/loss.py): the prediction
            # stays in [0, 1] like the label, the loss is the square of the metric.
            primary_loss = loss_fn(logit, y)
            if pairwise_weight > 0:
                rank_loss = within_page_rank_loss(logit, y, page_ids, pairwise_min_gap)
                loss = primary_loss + pairwise_weight * rank_loss
                rank_losses.append(rank_loss.item())
            else:
                loss = primary_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            primary_losses.append(primary_loss.item())
        # train_rmse is measured on augmented photographs while the weights were
        # still changing, so it is only a rough guide; val_rmse (fold runs) is
        # computed after the epoch on every photograph of the held-out fold.
        row = {"epoch": epoch, "train_rmse": math.sqrt(np.mean(primary_losses)),
               "seconds": round(time.time() - start)}
        if pairwise_weight > 0:
            row["train_rank_loss"] = float(np.mean(rank_losses))
        if val_dl is not None:
            row["val_rmse"] = rmse(
                va[TARGET], predict(model, val_dl, t["amp"], horizontal_flip_tta, rotation_tta))
        log.append(row)
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": model.state_dict(), "fold": a.fold},
               out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the four folds' files for the
        # out-of-fold RMSE in EXPERIMENTS.md.
        p = np.mean([predict(model, dl, t["amp"], horizontal_flip_tta, rotation_tta)
                     for dl in val_dls], axis=0)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
