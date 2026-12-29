from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vbrl.paths import model_root

from .preprocessing import imagenet_normalize, to_feature_map

REPO = "timm/vit_small_patch16_dinov3.lvd1689m"
REVISION = "3bf4720a82ec2066db88137180ff1f83a675cef0"
IMAGE_SIZE = 256
GRID = (16, 16)


def load(*, allow_download: bool = False) -> nn.Module:
  import timm
  from huggingface_hub import hf_hub_download
  from safetensors.torch import load_file

  path = hf_hub_download(
    REPO,
    "model.safetensors",
    revision=REVISION,
    cache_dir=model_root() / "huggingface",
    local_files_only=not allow_download,
  )
  model = timm.create_model("vit_small_patch16_dinov3", img_size=IMAGE_SIZE)
  model.load_state_dict(load_file(path))
  return model


def _tokens(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  images = F.interpolate(images, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bicubic")
  return backbone.forward_features(imagenet_normalize(images))


def spatial_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  patches = _tokens(backbone, images)[:, backbone.num_prefix_tokens :]
  return to_feature_map(patches, GRID)


def global_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return _tokens(backbone, images)[:, 0]


__all__ = ["global_features", "load", "spatial_features"]
