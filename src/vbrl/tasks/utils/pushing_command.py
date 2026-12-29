from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.tasks.manipulation.mdp import LiftingCommand, LiftingCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from .goal_marker import GOAL_MARKER_Z
from .near_object_start import NearObjectStart

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


def upright_pose(position: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  zero = torch.zeros_like(yaw)
  return torch.cat((position, quat_from_euler_xyz(zero, zero, yaw)), dim=-1)


class PushingCommand(LiftingCommand):
  cfg: PushingCommandCfg
  object_half_height: ClassVar[float]

  def __init__(self, cfg: PushingCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.target_yaw = torch.zeros(self.num_envs, device=self.device)
    self._overlap: torch.Tensor | None = None
    self._overlap_step: int | None = None
    self._markers: list[Entity] = [env.scene[name] for name in cfg.goal_markers]
    self._near_object_start = (
      NearObjectStart(env, self.object_half_height) if cfg.near_object_start else None
    )
    self.metrics = {}
    self._add_metrics("episode_success")

  def _add_metrics(self, *names: str) -> None:
    for name in names:
      self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

  @abstractmethod
  def _compute_overlap(self) -> torch.Tensor: ...

  @abstractmethod
  def _record(self, overlap: torch.Tensor, at_goal: torch.Tensor) -> None: ...

  @abstractmethod
  def _goal_boxes(self, env_id: int) -> Iterable[tuple[float, ...]]: ...

  def get_overlap(self) -> torch.Tensor:
    step = self._env.common_step_counter
    if self._overlap is None or self._overlap_step != step:
      self._overlap = self._compute_overlap()
      self._overlap_step = step
    return self._overlap

  def get_at_goal(self) -> torch.Tensor:
    overlap = self.get_overlap()
    at_goal = overlap.amin(-1) >= self.cfg.success_threshold
    self.episode_success = torch.maximum(self.episode_success, at_goal.float())
    self.metrics["episode_success"] = self.episode_success
    self._record(overlap, at_goal)
    return at_goal

  def _update_metrics(self) -> None:
    self.get_at_goal()

  def compute_success(self) -> torch.Tensor:
    return self.get_at_goal()

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = {
      name: value[env_ids].nanmean().item() for name, value in self.metrics.items()
    }
    super().reset(env_ids)
    return extras

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self._near_object_start:
      self._near_object_start.record_success(env_ids, self.episode_success[env_ids])
    self.episode_success[env_ids] = 0.0
    self._overlap_step = None

  def _write_object(
    self, env_ids: torch.Tensor, position: torch.Tensor, yaw: torch.Tensor
  ) -> None:
    pose = upright_pose(position, yaw)
    self.object.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    self.object.write_root_link_velocity_to_sim(
      torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
    )

  def _write_marker(
    self, marker: Entity, env_ids: torch.Tensor, xy: torch.Tensor, yaw: torch.Tensor
  ) -> None:
    height = self._env.scene.env_origins[env_ids, 2:] + GOAL_MARKER_Z
    pose = upright_pose(torch.cat((xy, height), dim=-1), yaw)
    marker.write_mocap_pose_to_sim(pose, env_ids=env_ids)

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    for env_id in visualizer.get_env_indices(self.num_envs):
      height = float(self.target_pos[env_id, 2])
      for part, (x, y, yaw, *half) in enumerate(self._goal_boxes(env_id)):
        cos, sin = math.cos(yaw), math.sin(yaw)
        visualizer.add_box(
          center=np.array((x, y, height)),
          size=np.array((*half, self.object_half_height)),
          mat=np.array(((cos, -sin, 0.0), (sin, cos, 0.0), (0.0, 0.0, 1.0))),
          color=self.cfg.viz.target_color,
          label=f"goal_{part}_{env_id}",
        )


@dataclass(kw_only=True)
class PushingCommandCfg(LiftingCommandCfg):
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  debug_vis: bool = True
  success_threshold: float = 0.90
  goal_position_bias: float = 0.0
  goal_yaw_bias: float = 0.0
  goal_markers: tuple[str, ...] = ()
  near_object_start: bool = False


__all__ = ["PushingCommand", "PushingCommandCfg"]
