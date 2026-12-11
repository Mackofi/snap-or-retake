"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True,
            horizontal_flip_tta: bool = False,
            rotation_tta: bool = False) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order."""
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        with autocast(dev, amp):
            if rotation_tta:
                views = []
                for k in range(4):
                    rotated = torch.rot90(x, k, (-2, -1))
                    views.append(to_prediction(model(rotated)))
                    if horizontal_flip_tta:
                        views.append(to_prediction(model(rotated.flip(-1))))
                p = torch.stack(views).mean(dim=0)
            else:
                p = to_prediction(model(x))
            if horizontal_flip_tta and not rotation_tta:
                p = (p + to_prediction(model(x.flip(-1)))) / 2
            out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
