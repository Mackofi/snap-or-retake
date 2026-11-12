"""Pool the four validation folds and report the out-of-fold RMSE.

    python scripts/oof.py models/reference
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate pooled out-of-fold RMSE")
    parser.add_argument("model_dir", help="folder containing the four *_val.csv files")
    args = parser.parse_args()

    files = sorted(Path(args.model_dir).glob("*_val.csv"))
    if len(files) != 4:
        parser.error(f"{args.model_dir} contains {len(files)} *_val.csv files; expected 4")

    folds = []
    for path in files:
        fold = pd.read_csv(path)
        missing = {"usability", "pred", "eval_ok"} - set(fold.columns)
        if missing:
            parser.error(f"{path} is missing required columns: {', '.join(sorted(missing))}")
        fold = fold.loc[fold["eval_ok"] == 1]
        folds.append(fold)
        rmse = np.sqrt(((fold["pred"] - fold["usability"]) ** 2).mean())
        print(f"{path.name}: RMSE {rmse:.4f} on {len(fold)}")

    pooled = pd.concat(folds, ignore_index=True)
    rmse = np.sqrt(((pooled["pred"] - pooled["usability"]) ** 2).mean())
    print(f"out-of-fold RMSE {rmse:.4f} on {len(pooled)} photographs")


if __name__ == "__main__":
    main()