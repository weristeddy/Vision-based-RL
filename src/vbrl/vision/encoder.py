from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

from .adapters import AdapterSpec

Extract = Callable[[nn.Module, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class EncoderSpec:
  build: Callable[[], nn.Module]
  channels: int
  grid: int
  spatial_features: Extract
  global_features: Extract | None = None
  frozen: bool = True
  batch_size: int = 128


class VisualEncoder(nn.Module):
  def __init__(self, spec: EncoderSpec, adapter: AdapterSpec) -> None:
    super().__init__()
    self.backbone = spec.build()
    self.adapter, self.output_dim = adapter.build(spec.channels, spec.grid)
    self.extract = spec.spatial_features if adapter.spatial else spec.global_features
    self.frozen = spec.frozen
    self.batch_size = spec.batch_size
    if self.frozen:
      self.backbone.requires_grad_(False).eval()

  def train(self, mode: bool = True) -> VisualEncoder:
    super().train(mode)
    if self.frozen:
      self.backbone.eval()
    return self

  def _extract(self, images: torch.Tensor) -> torch.Tensor:
    if images.dtype == torch.uint8:
      images = images.float() / 255.0
    device = images.device.type
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
      return self.extract(self.backbone, images)

  def encode(self, images: torch.Tensor) -> torch.Tensor:
    if not self.frozen:
      return self._extract(images)
    if len(images) > self.batch_size:
      return torch.cat([self.encode(chunk) for chunk in images.split(self.batch_size)])
    with torch.inference_mode():
      features = self._extract(images)
    return features.clone()

  def adapt(self, features: torch.Tensor) -> torch.Tensor:
    return self.adapter(features.float())

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    return self.adapt(self.encode(images))


__all__ = ["EncoderSpec", "Extract", "VisualEncoder"]
