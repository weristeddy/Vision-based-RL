from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp import resolve_env_ids
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import sample_gaussian, sample_uniform

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def reset_joints_with_gaussian_offset(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  position_std: float,
  asset_cfg: SceneEntityCfg,
) -> None:
  ids = resolve_env_ids(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  data = asset.data
  joints = torch.as_tensor(asset_cfg.joint_ids, device=env.device)
  joint_pos = data.default_joint_pos[ids][:, joints].clone()
  joint_pos += sample_gaussian(0.0, position_std, joint_pos.shape, device=env.device)
  low, high = data.soft_joint_pos_limits[ids][:, joints].unbind(-1)
  asset.write_joint_state_to_sim(
    joint_pos.clamp(low, high),
    data.default_joint_vel[ids][:, joints].clone(),
    env_ids=ids,
    joint_ids=joints,
  )


@requires_model_fields("mat_rgba")
def shared_material_rgb(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  entity_names: tuple[str, ...],
  ranges: tuple[tuple[float, float], ...],
) -> None:
  ids = resolve_env_ids(env, env_ids)
  low, high = torch.tensor(ranges, device=env.device).unbind(-1)
  rgb = sample_uniform(low, high, (len(ids), 3), env.device)
  materials = torch.cat([env.scene[name].indexing.mat_ids for name in entity_names])
  env.sim.model.mat_rgba[ids[:, None], materials, :3] = rgb[:, None]


@requires_model_fields("geom_friction")
def randomize_object_table_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mean: float,
  std: float,
  object_cfg: SceneEntityCfg,
  table_cfg: SceneEntityCfg,
) -> None:
  ids = resolve_env_ids(env, env_ids)
  friction = sample_gaussian(mean, std, (len(ids), 1), device=env.device)
  for asset_cfg in (object_cfg, table_cfg):
    geoms = env.scene[asset_cfg.name].indexing.geom_ids[asset_cfg.geom_ids]
    env.sim.model.geom_friction[ids[:, None], geoms, 0] = friction.clamp_min(0.0)


__all__ = [
  "randomize_object_table_friction",
  "reset_joints_with_gaussian_offset",
  "shared_material_rgb",
]
