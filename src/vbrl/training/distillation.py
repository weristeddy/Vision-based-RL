from __future__ import annotations

from dataclasses import dataclass, field

import torch
from mjlab.rl import RslRlModelCfg
from mjlab.rl.config import RslRlBaseRunnerCfg
from rsl_rl.algorithms import Distillation
from rsl_rl.env import VecEnv
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from vbrl.vision.model import cache_features


@dataclass
class VisualDistillationCfg:
  num_learning_epochs: int = 2
  gradient_length: int = 4
  learning_rate: float = 1.0e-3
  max_grad_norm: float = 1.0
  loss_type: str = "mse"
  optimizer: str = "adam"
  class_name: str = "vbrl.training.distillation:VisualDistillation"


@dataclass
class DistillationRunnerCfg(RslRlBaseRunnerCfg):
  student: RslRlModelCfg = field(default_factory=RslRlModelCfg)
  teacher: RslRlModelCfg = field(default_factory=RslRlModelCfg)
  algorithm: VisualDistillationCfg = field(default_factory=VisualDistillationCfg)
  class_name: str = "DistillationRunner"
  evaluation_scenes: tuple[str, ...] = ()


class VisualDistillation(Distillation):
  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> VisualDistillation:
    steps, cfg["num_steps_per_env"] = cfg["num_steps_per_env"], 0
    algorithm = Distillation.construct_algorithm(obs, env, cfg, device)
    cfg["num_steps_per_env"] = steps
    stored = cache_features(algorithm._raw_student, obs.to(device))
    algorithm.storage = RolloutStorage(
      "distillation", env.num_envs, steps, stored, [env.num_actions], device
    )
    return algorithm

  def act(self, obs: TensorDict) -> torch.Tensor:
    return super().act(cache_features(self._raw_student, obs))


__all__ = ["DistillationRunnerCfg", "VisualDistillation", "VisualDistillationCfg"]
