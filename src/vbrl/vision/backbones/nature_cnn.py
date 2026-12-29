from __future__ import annotations

import torch
import torch.nn as nn


class NatureCnn(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.trunk = nn.Sequential(
      nn.Conv2d(3, 32, kernel_size=8, stride=4),
      nn.ReLU(),
      nn.Conv2d(32, 64, kernel_size=4, stride=2),
      nn.ReLU(),
      nn.Conv2d(64, 64, kernel_size=3),
      nn.ReLU(),
    )

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    return self.trunk(images)


def spatial_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return backbone(images)


__all__ = ["NatureCnn", "spatial_features"]
