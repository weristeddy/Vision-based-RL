from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _in_base(robot: Entity, position: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
  inverse = quat_inv(robot.data.root_link_quat_w)
  offset = position - robot.data.root_link_pos_w
  return torch.cat((quat_apply(inverse, offset), quat_mul(inverse, quat)), dim=-1)


def qpos(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.joint_pos


def qvel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.joint_vel


def target_qpos(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.get_term("joint_pos").target


def tcp_pose(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  data = env.scene["robot"].data
  site = asset_cfg.site_ids[0]
  return _in_base(
    env.scene["robot"], data.site_pos_w[:, site], data.site_quat_w[:, site]
  )


def obj_pose(env: ManagerBasedRlEnv, object_name: str) -> torch.Tensor:
  data = env.scene[object_name].data
  return _in_base(env.scene["robot"], data.root_link_pos_w, data.root_link_quat_w)


__all__ = ["obj_pose", "qpos", "qvel", "target_qpos", "tcp_pose"]
