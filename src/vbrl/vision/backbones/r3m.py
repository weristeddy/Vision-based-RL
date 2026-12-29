from __future__ import annotations

import os
from unittest import mock

import torch
import torch.nn as nn

from vbrl.paths import model_root

from .preprocessing import imagenet_normalize

FILES = ("model.pt", "config.yaml")


def load(*, allow_download: bool = False) -> nn.Module:
  from r3m import load_r3m

  home = model_root() / "r3m"
  weights = home / ".r3m" / "r3m_50"
  if not allow_download and not all((weights / name).is_file() for name in FILES):
    raise FileNotFoundError(f"No R3M weights in {weights}; run vbrl-fetch-backbones.")
  with mock.patch.dict(os.environ, HOME=str(home)):
    return load_r3m("resnet50").module


def _layer_features(
  backbone: nn.Module, images: torch.Tensor, layers: int
) -> torch.Tensor:
  resnet = backbone.convnet
  x = resnet.relu(resnet.bn1(resnet.conv1(imagenet_normalize(images))))
  x = resnet.maxpool(x)
  for layer in (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4)[:layers]:
    x = layer(x)
  return x


def layer3_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return _layer_features(backbone, images, 3)


def layer4_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return _layer_features(backbone, images, 4)


def global_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return backbone(images * 255.0)


__all__ = ["global_features", "layer3_features", "layer4_features", "load"]
