from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

DISTANCE_SCALE = 5.0
REACH_WEIGHT = 0.05
SUCCESS_REWARD = 3.0


def push_t_dense_reward(
  env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  at_goal = command.get_at_goal()
  tcp = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids[0]]
  tcp_distance = command.distance_to_object(tcp)

  orientation = 1.0 - command.metrics["yaw_error"] / torch.pi
  position = 1.0 - torch.tanh(DISTANCE_SCALE * command.metrics["position_error"])
  reach = (1.0 - torch.tanh(DISTANCE_SCALE * tcp_distance)).clamp_min(0.0).sqrt()
  reward = 0.5 * orientation + 0.5 * position.square() + REACH_WEIGHT * reach
  return torch.where(at_goal, SUCCESS_REWARD, reward) / SUCCESS_REWARD


__all__ = ["push_t_dense_reward"]
