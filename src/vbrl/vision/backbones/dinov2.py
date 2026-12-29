from __future__ import annotations

import torch
import torch.nn as nn

from vbrl.paths import model_root

from .preprocessing import imagenet_normalize, to_feature_map

REPO = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH_SIZE = 14


def load(*, allow_download: bool = False) -> nn.Module:
  from transformers import AutoModel

  return AutoModel.from_pretrained(
    REPO,
    revision=REVISION,
    cache_dir=model_root() / "huggingface",
    local_files_only=not allow_download,
  )


def spatial_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  tokens = backbone(imagenet_normalize(images)).last_hidden_state
  grid = images.shape[-2] // PATCH_SIZE, images.shape[-1] // PATCH_SIZE
  return to_feature_map(tokens[:, 1:], grid)


def global_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return backbone(imagenet_normalize(images)).pooler_output


__all__ = ["global_features", "load", "spatial_features"]
