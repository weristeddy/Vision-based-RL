from __future__ import annotations

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_normalize(images: torch.Tensor) -> torch.Tensor:
  mean = images.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
  std = images.new_tensor(IMAGENET_STD).view(3, 1, 1)
  return (images - mean) / std


def to_feature_map(patches: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
  return patches.transpose(1, 2).unflatten(2, grid)


__all__ = ["imagenet_normalize", "to_feature_map"]
