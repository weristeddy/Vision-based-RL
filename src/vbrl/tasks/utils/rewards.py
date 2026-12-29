from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

VERTICAL_NORMAL_Z = 0.7


def ee_tilt(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  quat = env.scene[asset_cfg.name].data.site_quat_w[:, asset_cfg.site_ids[0]]
  forward = quat.new_tensor((1.0, 0.0, 0.0)).expand(len(quat), 3)
  return 1.0 + quat_apply(quat, forward)[:, 2]


def at_goal_static(
  env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  at_goal = env.command_manager.get_term(command_name).get_at_goal()
  velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  return at_goal * (1.0 - torch.tanh(5.0 * torch.linalg.vector_norm(velocity, dim=-1)))


def table_touch(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  return (env.scene[sensor_name].data.found > 0).any(dim=-1).float()


def max_contact_force_on_face(
  env: ManagerBasedRlEnv, sensor_name: str, vertical: bool
) -> torch.Tensor:
  data = env.scene[sensor_name].data
  is_vertical = data.normal[..., 2].abs() > VERTICAL_NORMAL_Z
  selected = (data.found > 0) & (is_vertical == vertical)
  force = torch.nan_to_num(torch.linalg.vector_norm(data.force, dim=-1), nan=0.0)
  return torch.where(selected, force, 0.0).amax(dim=-1)


def reward_weight_from_step(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  step: int,
  weight: float,
) -> dict[str, torch.Tensor]:
  term = env.reward_manager.get_term_cfg(reward_name)
  if env.common_step_counter >= step:
    term.weight = weight
  return {"weight": torch.tensor(term.weight)}


__all__ = [
  "at_goal_static",
  "ee_tilt",
  "max_contact_force_on_face",
  "reward_weight_from_step",
  "table_touch",
]
