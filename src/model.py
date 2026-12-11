"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ChannelsLastToFirst(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 3, 1, 2).contiguous()


class DinoV2PatchMap(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        self.encoder = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14",
            pretrained=pretrained, trust_repo=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder.forward_features(x)["x_norm_patchtokens"]
        height, width = x.shape[-2] // 14, x.shape[-1] // 14
        if tokens.shape[1] != height * width:
            raise ValueError(
                f"DINOv2 produced {tokens.shape[1]} patch tokens for a {height}x{width} grid"
            )
        return tokens.transpose(1, 2).reshape(x.shape[0], 384, height, width)


class Siglip2PatchMap(nn.Module):
    model_id = "google/siglip2-base-patch16-512"

    def __init__(self, pretrained: bool):
        super().__init__()
        from transformers import SiglipVisionConfig, SiglipVisionModel

        if pretrained:
            self.encoder = SiglipVisionModel.from_pretrained(self.model_id)
        else:
            config = SiglipVisionConfig.from_pretrained(self.model_id)
            self.encoder = SiglipVisionModel(config)
        self.patch_size = int(self.encoder.config.patch_size)
        self.width = int(self.encoder.config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        tokens = self.encoder(pixel_values=x).last_hidden_state
        if tokens.shape[1] != grid_h * grid_w:
            raise ValueError(
                f"SigLIP2 returned {tokens.shape[1]} tokens for a {grid_h}x{grid_w} grid"
            )
        return tokens.transpose(1, 2).reshape(batch, self.width, grid_h, grid_w)


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)

def split_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, nn.Module, int]:
    """Split a supported torchvision ImageNet network into features and its classifier width."""
    if arch == "dinov2_vits14":
        return DinoV2PatchMap(pretrained), nn.Identity(), 384
    if arch == "siglip2_base_patch16_512":
        trunk = Siglip2PatchMap(pretrained)
        return trunk, nn.Identity(), trunk.width
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)   # None: random weights
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, net.fc.in_features
    if arch.startswith(("convnext", "efficientnet")):
        return net.features, nn.Identity(), net.classifier[-1].in_features
    if arch.startswith("swin"):
        tail = nn.Sequential(net.norm, ChannelsLastToFirst())
        return net.features, tail, net.head.in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5, pooling: str = "mean_max",
                 tiles: bool = False, auxiliary_rating: bool = False,
                 multi_level: bool = False, auxiliary_metadata: bool = False,
                 head_type: str = "linear"):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)
        if pooling not in {"mean_max", "mean_max_attention"}:
            raise ValueError(f"unknown pooling mode {pooling!r}")
        self.attention = nn.Conv2d(width, 1, kernel_size=1) if pooling == "mean_max_attention" else None
        if self.attention is not None:
            nn.init.zeros_(self.attention.weight)
            nn.init.zeros_(self.attention.bias)
        if multi_level and self.attention is not None:
            raise ValueError("multi-level pooling currently requires pooling='mean_max'")
        if multi_level and not arch.startswith("resnet"):
            raise ValueError("multi-level pooling currently requires a ResNet backbone")
        # with tiles, each tile's mean and max features are pooled again, mean and max over the tiles
        self.tiles = tiles
        self.multi_level = multi_level
        n_pools = 3 if self.attention is not None else 2
        if multi_level:
            stage_widths = [self._layer_width(self.trunk[index]) for index in (4, 5, 6)]
            stage_widths.append(width)
            feature_width = 2 * sum(stage_widths) * (2 if tiles else 1)
        else:
            feature_width = n_pools * width * (2 if tiles else 1)
        normalize_features = multi_level or arch.startswith(
            ("convnext", "efficientnet", "swin", "dinov2", "siglip2")
        )
        self.feature_norm = nn.BatchNorm1d(feature_width) if normalize_features else nn.Identity()
        if head_type == "linear":
            self.head = nn.Linear(feature_width, 1)
            output_layer = self.head
        elif head_type == "sigmoid_mlp":
            self.head = nn.Sequential(
                nn.Linear(feature_width, 256),
                nn.Sigmoid(),
                nn.Linear(256, 1),
            )
            output_layer = self.head[-1]
        else:
            raise ValueError(f"unknown regression head {head_type!r}")
        self.rating_head = nn.Linear(feature_width, 1) if auxiliary_rating else None
        self.size_head = nn.Linear(feature_width, 1) if auxiliary_metadata else None
        self.language_head = nn.Linear(feature_width, 2) if auxiliary_metadata else None
        mean, std = (
            ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            if arch.startswith("siglip2")
            else (IMAGENET_MEAN, IMAGENET_STD)
        )
        self.register_buffer("rgb_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(std).view(1, 3, 1, 1))

        # the head starts as SmallCNN's does: the untrained network predicts the training mean
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(output_layer.weight, std=1e-3)
        nn.init.constant_(output_layer.bias, math.log(p / (1 - p)))
        # TASK 2a: the parts that do not learn
        self.frozen = {"none": [], "trunk": [self.trunk], "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            for p in part.parameters():
                p.requires_grad = False

    @staticmethod
    def _layer_width(layer: nn.Sequential) -> int:
        block = layer[-1]
        return block.conv3.out_channels if hasattr(block, "conv3") else block.conv2.out_channels
    def train(self, mode: bool = True) -> "PretrainedCNN":
        super().train(mode)
        for part in self.frozen:
            part.eval()                                                        # TODO 9: frozen parts back to eval mode
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.feature_norm(self._pooled_features(x))
        return self.head(self.drop(f)).squeeze(1)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rating_head is None:
            raise RuntimeError("auxiliary rating head was not enabled for this model")
        f = self.drop(self.feature_norm(self._pooled_features(x)))
        return self.head(f).squeeze(1), self.rating_head(f).squeeze(1)

    def forward_with_metadata(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size_head is None or self.language_head is None:
            raise RuntimeError("auxiliary metadata heads were not enabled for this model")
        f = self.drop(self.feature_norm(self._pooled_features(x)))
        return (
            self.head(f).squeeze(1),
            self.size_head(f).squeeze(1),
            self.language_head(f),
        )

    def _pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        n_tiles = None
        if x.dim() == 5:                                   # (batch, tiles, channels, h, w)
            if not self.tiles:
                raise ValueError("tile input given to a network built without tiles")
            n_tiles = x.shape[1]
            x = x.flatten(0, 1)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        elif x.shape[1] != 3:
            raise ValueError(f"expected 1 or 3 input channels, got {x.shape[1]}")
        x = (x - self.rgb_mean) / self.rgb_std
        if self.multi_level:
            levels = []
            for index, layer in enumerate(self.trunk):
                x = layer(x)
                if index >= 4:
                    levels.append(x)
            levels.append(self.tail(x))
            f = torch.cat(
                [pool for level in levels for pool in (level.mean((2, 3)), level.amax((2, 3)))],
                dim=1,
            )
        else:
            f = self.tail(self.trunk(x))
            pools = [f.mean(dim=[2, 3]), f.amax(dim=[2, 3])]
            if self.attention is not None:
                weights = torch.softmax(self.attention(f).flatten(2), dim=-1)
                pools.append((f.flatten(2) * weights).sum(dim=-1))
            f = torch.cat(pools, dim=1)
        if n_tiles is not None:
            f = f.unflatten(0, (-1, n_tiles))
            f = torch.cat([f.mean(dim=1), f.amax(dim=1)], dim=1)
        return f


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway)."""
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    return PretrainedCNN(name, pretrained=pretrained and m.get("pretrained", True),
                         freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0), prior=prior,
                         pooling=m.get("pooling", "mean_max"), tiles=bool(cfg["data"].get("tiles")),
                         auxiliary_rating=m.get("auxiliary_rating", False),
                         multi_level=m.get("multi_level", False),
                         auxiliary_metadata=m.get("auxiliary_metadata", False),
                         head_type=m.get("head_type", "linear"))



def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
