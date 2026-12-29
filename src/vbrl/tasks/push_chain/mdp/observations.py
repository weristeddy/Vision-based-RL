from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_inv

from vbrl.tasks.utils.geometry import yaw_from_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _links_in_base(
  env: ManagerBasedRlEnv, position: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
  robot = env.scene["robot"].data
  inverse = quat_inv(robot.root_link_quat_w)[:, None].expand(-1, position.shape[1], -1)
  local = quat_apply(inverse, position - robot.root_link_pos_w[:, None])
  yaw = yaw - yaw_from_quat(robot.root_link_quat_w)[:, None]
  sin_cos = torch.stack((torch.sin(yaw), torch.cos(yaw)), dim=-1)
  return torch.cat((local, sin_cos), dim=-1).flatten(1)


def target_pose(
  env: ManagerBasedRlEnv, command_name: str, biased: bool = False
) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  links = command.observed_links if biased else command.target_links
  height = command.target_pos[:, None, 2:].expand(-1, links.shape[1], -1)
  return _links_in_base(env, torch.cat((links[..., :2], height), -1), links[..., 2])


def chain_pose(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  position = command.object.data.body_link_pos_w[:, command.link_ids]
  return _links_in_base(env, position, command.chain_links()[..., 2])


def chain_errors(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  errors = env.command_manager.get_term(command_name).goal_errors()
  position, yaw, hinges = errors[:, :2], errors[:, 2:3], errors[:, 3:]
  return torch.cat((position, torch.sin(yaw), torch.cos(yaw), hinges), dim=-1)


def link_overlaps(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return env.command_manager.get_term(command_name).get_overlap()


def tcp_to_chain(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return env.command_manager.get_term(command_name).tcp_distance()[:, None]


__all__ = [
  "chain_errors",
  "chain_pose",
  "link_overlaps",
  "target_pose",
  "tcp_to_chain",
]
