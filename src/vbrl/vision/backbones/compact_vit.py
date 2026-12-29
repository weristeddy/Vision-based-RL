from __future__ import annotations

import torch
import torch.nn as nn

from .preprocessing import to_feature_map

WIDTH = 128
PATCH_SIZE = 16
GRID = (14, 14)


class Block(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.norm1 = nn.LayerNorm(WIDTH)
    self.attn = nn.MultiheadAttention(WIDTH, num_heads=8, bias=False, batch_first=True)
    self.norm2 = nn.LayerNorm(WIDTH)
    self.mlp = nn.Sequential(
      nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)
    )

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    x = self.norm1(tokens)
    tokens = tokens + self.attn(x, x, x, need_weights=False)[0]
    return tokens + self.mlp(self.norm2(tokens))


class CompactVit(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.patch_embed = nn.Conv2d(3, WIDTH, PATCH_SIZE, stride=PATCH_SIZE)
    self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
    self.pos_embed = nn.Parameter(torch.zeros(1, GRID[0] * GRID[1] + 1, WIDTH))
    self.blocks = nn.ModuleList(Block() for _ in range(4))
    self.norm = nn.LayerNorm(WIDTH)
    nn.init.trunc_normal_(self.cls_token, std=0.02)
    nn.init.trunc_normal_(self.pos_embed, std=0.02)

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    patches = self.patch_embed(images).flatten(2).transpose(1, 2)
    cls = self.cls_token.expand(len(patches), -1, -1)
    tokens = torch.cat((cls, patches), dim=1) + self.pos_embed
    for block in self.blocks:
      tokens = block(tokens)
    return self.norm(tokens)


def spatial_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return to_feature_map(backbone(images)[:, 1:], GRID)


def global_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
  return backbone(images)[:, 0]


__all__ = ["CompactVit", "global_features", "spatial_features"]
