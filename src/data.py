"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def letterbox(path: Path, size: int, color: bool = False) -> np.ndarray:
    """The photograph as uint8: long side scaled to `size`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.
    """
    if color:
        im = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape[:2]
    s = size / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    shape = (size, size, 3) if color else (size, size)
    out = np.full(shape, GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, size, size) in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, color: bool = False):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift, self.color = size, augment, max_shift, color

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = letterbox(self.paths[i], self.size, color=self.color)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                padding = ((s, s), (s, s), (0, 0)) if x.ndim == 3 else s
                pad = np.pad(x, padding, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size, dx:dx + self.size]
        x = np.ascontiguousarray(x.transpose(2, 0, 1) if x.ndim == 3 else x[None])
        x = torch.from_numpy(x).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


def raw_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["raw"]) / split / f"{image_id}.jpg"


def tile_corners(gray: np.ndarray, crop: int, offset: int = 0) -> list[tuple[int, int, float]]:
    """Non-overlapping `crop` windows on a grid starting `offset` px in, each scored by its fine detail.

    The score is the mean absolute high-pass response at quarter resolution:
    printed text gives many strokes per window, the page border or the table
    one line, so the text-bearing windows come first.
    """
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = np.abs(small - cv2.GaussianBlur(small, (0, 0), 2.0))
    integral = cv2.integral(detail)
    c4 = crop // 4
    out = []
    for top in range(offset, h - crop + 1, crop):
        for left in range(offset, w - crop + 1, crop):
            top_idx, left_idx = top // 4, left // 4
            s = (
                integral[top_idx + c4, left_idx + c4]
                - integral[top_idx, left_idx + c4]
                - integral[top_idx + c4, left_idx]
                + integral[top_idx, left_idx]
            )
            out.append((top, left, float(s)))
    out.sort(key=lambda r: -r[2])
    return out


def tiles(path: Path, crop: int, k: int, rng: np.random.Generator | None = None,
          offset: int = 0, scale: float = 1.0) -> np.ndarray:
    """`k` crops of `crop` px at `scale` times the photograph's own resolution, as uint8 (k, crop, crop).

    Without `rng`: the k most detailed windows of the grid that starts
    `offset` px in, the same on every call.
    With `rng` (training): k windows drawn from the 2k most detailed, each
    shifted by up to half a window, so the network sees many different crops.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    if h < crop + offset or w < crop + offset:    # the few heavily downscaled uploads
        pad = np.full((max(h, crop + offset), max(w, crop + offset)), GREY, np.uint8)
        pad[:h, :w] = gray
        gray, (h, w) = pad, pad.shape
    cand = tile_corners(gray, crop, offset if rng is None else 0)
    if rng is None:
        chosen = [cand[i % len(cand)][:2] for i in range(k)]
    else:
        pool = cand[:max(k, 2 * k)]
        idx = rng.choice(len(pool), size=k, replace=len(pool) < k)
        chosen = []
        for i in idx:
            top, left = pool[i][:2]
            top = int(np.clip(top + rng.integers(-crop // 2, crop // 2 + 1), 0, h - crop))
            left = int(np.clip(left + rng.integers(-crop // 2, crop // 2 + 1), 0, w - crop))
            chosen.append((top, left))
    return np.stack([gray[top:top + crop, left:left + crop] for top, left in chosen])


class Tiles(Dataset):
    """Photographs as `k` native-resolution crops, float tensors (k, 1, crop, crop) in [0, 1].

    The label is about whether an OCR engine can read the full-resolution
    photograph; a downscaled page hides the stroke-level blur that decides it.
    With `augment`, the crops are drawn at random (see `tiles`) and each is
    mirrored left-right with probability 1/2.
    """

    def __init__(self, paths, targets=None, crop: int = 320, k: int = 8, augment: bool = False,
                 offset: int = 0, scale: float = 1.0):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.crop, self.k, self.augment, self.offset, self.scale = crop, k, augment, offset, scale

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        rng = np.random.default_rng(np.random.randint(2**31)) if self.augment else None
        x = tiles(self.paths[i], self.crop, self.k, rng, self.offset, self.scale)
        if self.augment:
            flip = np.random.rand(self.k) < 0.5
            x[flip] = x[flip][:, :, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(x[:, None])).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


def make_dataset(cfg: dict, split: str, ids, targets=None, augment: bool = False,
                 tile_offset: int = 0, tile_k: int | None = None) -> Dataset:
    """The dataset the config asks for: letterboxed pages from the cache, or native-resolution tiles.

    `tile_k` overrides the number of tiles (prediction may read more of the page than training).
    """
    d = cfg["data"]
    if d.get("tiles"):
        return Tiles([raw_path(cfg, split, i) for i in ids], targets, crop=d["tiles"]["crop"],
                     k=tile_k or d["tiles"]["k"], augment=augment, offset=tile_offset,
                     scale=d["tiles"].get("scale", 1.0))
    return Photos([cache_path(cfg, split, i) for i in ids], targets, size=d["image_size"],
                  augment=augment, max_shift=cfg["train"]["max_shift"], color=d.get("color", False))


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
