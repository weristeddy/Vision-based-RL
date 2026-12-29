from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_DIM = 256
AFA_HEAD_DIM = 64


@dataclass(frozen=True)
class AdapterSpec:
  build: Callable[[int, int], tuple[nn.Module, int]]
  spatial: bool


class L2Normalize(nn.Module):
  def forward(self, features: torch.Tensor) -> torch.Tensor:
    return F.normalize(features, dim=-1)


class AttentionPool(nn.Module):
  def __init__(self, channels: int, head_dim: int = AFA_HEAD_DIM) -> None:
    super().__init__()
    self.head_dim = head_dim
    self.latent = nn.Parameter(torch.zeros(1, 1, channels))
    self.q = nn.Linear(channels, channels)
    self.kv = nn.Linear(channels, 2 * channels)
    self.q_norm = nn.LayerNorm(head_dim)
    self.k_norm = nn.LayerNorm(head_dim)
    self.norm = nn.LayerNorm(channels)
    nn.init.trunc_normal_(self.latent, std=channels**-0.5)

  def _heads(self, tokens: torch.Tensor) -> torch.Tensor:
    return tokens.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    tokens = features.flatten(2).transpose(1, 2)
    tokens = tokens / tokens.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    query = self._heads(self.q(self.latent.expand(len(tokens), -1, -1)))
    key, value = (self._heads(x) for x in self.kv(tokens).chunk(2, dim=-1))
    pooled = F.scaled_dot_product_attention(self.q_norm(query), self.k_norm(key), value)
    return pooled.transpose(1, 2).flatten(1)


def global_normalized(channels: int, grid: int) -> tuple[nn.Module, int]:
  return nn.Sequential(L2Normalize(), nn.LayerNorm(channels)), channels


def svea(channels: int, grid: int) -> tuple[nn.Module, int]:
  layers = (nn.Linear(channels, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM), nn.Tanh())
  return nn.Sequential(*layers), HIDDEN_DIM


def flatten_relu(channels: int, grid: int) -> tuple[nn.Module, int]:
  layers = OrderedDict(
    flatten=nn.Flatten(),
    proj=nn.Linear(channels * grid**2, HIDDEN_DIM),
    activation=nn.ReLU(),
  )
  return nn.Sequential(layers), HIDDEN_DIM


def afa(channels: int, grid: int) -> tuple[nn.Module, int]:
  pool = nn.Sequential(OrderedDict(pool=AttentionPool(channels)))
  return nn.Sequential(pool, nn.LayerNorm(channels)), channels


__all__ = ["AdapterSpec", "afa", "flatten_relu", "global_normalized", "svea"]
