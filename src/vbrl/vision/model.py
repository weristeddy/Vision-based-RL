from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.models import CNNModel, MLPModel
from rsl_rl.modules import HiddenState
from tensordict import TensorDict

from .registry import build_encoder


class VisionModel(CNNModel):
  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    *,
    cnn_cfg: dict[str, str],
    **kwargs,
  ) -> None:
    self._get_obs_dim(obs, obs_groups, obs_set)
    encoders = {
      group: build_encoder(cnn_cfg["architecture"]) for group in self.obs_groups_2d
    }
    self.cnn_latent_dim = sum(encoder.output_dim for encoder in encoders.values())
    MLPModel.__init__(self, obs, obs_groups, obs_set, output_dim, **kwargs)
    self.cnns = nn.ModuleDict(encoders)

  def cache_features(self, obs: TensorDict) -> TensorDict:
    cached = obs.clone(recurse=False)
    for group in self.obs_groups_2d:
      encoder = self.cnns[group]
      if encoder.frozen:
        features = encoder.encode(cached.pop(group))
        cached[f"{group}_features"] = features.to(torch.bfloat16)
    return cached

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    latents = [MLPModel.get_latent(self, obs)]
    for group in self.obs_groups_2d:
      encoder, features = self.cnns[group], f"{group}_features"
      if features in obs.keys():
        latents.append(encoder.adapt(obs[features]))
      else:
        latents.append(encoder(obs[group]))
    return torch.cat(latents, dim=-1)


def cache_features(model: nn.Module, obs: TensorDict) -> TensorDict:
  return model.cache_features(obs) if isinstance(model, VisionModel) else obs


__all__ = ["VisionModel", "cache_features"]
