from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_inv, wrap_to_pi

from vbrl.tasks.utils.geometry import yaw_from_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _sin_cos(yaw: torch.Tensor) -> torch.Tensor:
  return torch.stack((torch.sin(yaw), torch.cos(yaw)), dim=-1)


def target_pose(
  env: ManagerBasedRlEnv, command_name: str, biased: bool = False
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  robot = env.scene["robot"].data
  position = quat_apply(
    quat_inv(robot.root_link_quat_w), command.target_pos - robot.root_link_pos_w
  )
  yaw = command.target_yaw - yaw_from_quat(robot.root_link_quat_w)
  if biased:
    position = position + command.goal_position_bias
    yaw = yaw + command.goal_yaw_bias
  return torch.cat((position, _sin_cos(yaw)), dim=-1)


def relative_yaw(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  return _sin_cos(wrap_to_pi(command.target_yaw - command.object_yaw()))


__all__ = ["relative_yaw", "target_pose"]
