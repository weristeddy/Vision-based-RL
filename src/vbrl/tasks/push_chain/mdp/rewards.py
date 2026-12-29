from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

LANDMARK_SCALE_M = 0.10
REACH_SCALE = 5.0
REACH_WEIGHT = 0.05


def chain_dense_reward(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  shape = torch.exp(-command.landmark_distance() / LANDMARK_SCALE_M)
  reach = 1.0 - torch.tanh(REACH_SCALE * command.tcp_distance())
  reward = shape + REACH_WEIGHT * reach.clamp_min(0.0).sqrt() + command.get_at_goal()
  return reward / (2.0 + REACH_WEIGHT)


__all__ = ["chain_dense_reward"]
