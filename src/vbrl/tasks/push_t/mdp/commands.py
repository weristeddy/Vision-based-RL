from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.utils.lab_api.math import sample_uniform, wrap_to_pi

from vbrl.tasks.utils.geometry import rotate, yaw_from_quat
from vbrl.tasks.utils.pushing_command import PushingCommand, PushingCommandCfg

from ..geometry import CROSSBAR, HALF_HEIGHT, STEM, t_footprint

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class PushTCommand(PushingCommand):
  cfg: PushTCommandCfg
  object_half_height = HALF_HEIGHT

  def __init__(self, cfg: PushTCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.footprint = t_footprint(self.device)
    self.goal_position_bias = torch.zeros(self.num_envs, 3, device=self.device)
    self.goal_yaw_bias = torch.zeros(self.num_envs, device=self.device)
    self._add_metrics("position_error", "yaw_error", "overlap", "final_success")

  @property
  def command(self) -> torch.Tensor:
    return torch.cat((self.target_pos, self.target_yaw[:, None]), dim=-1)

  def object_yaw(self) -> torch.Tensor:
    return yaw_from_quat(self.object.data.root_link_quat_w)

  def distance_to_object(self, points: torch.Tensor) -> torch.Tensor:
    offset = points - self.object.data.root_link_pos_w
    local = rotate(offset[:, :2], -self.object_yaw())
    return torch.hypot(self.footprint.signed_distance(local).abs(), offset[:, 2])

  def _compute_overlap(self) -> torch.Tensor:
    pose = torch.cat(
      (self.object.data.root_link_pos_w[:, :2], self.object_yaw()[:, None]), dim=-1
    )
    goal = torch.cat((self.target_pos[:, :2], self.target_yaw[:, None]), dim=-1)
    return self.footprint.overlap(pose, goal)[:, None]

  def _record(self, overlap: torch.Tensor, at_goal: torch.Tensor) -> None:
    offset = self.target_pos - self.object.data.root_link_pos_w
    self.metrics["position_error"] = torch.linalg.vector_norm(offset[:, :2], dim=-1)
    self.metrics["yaw_error"] = wrap_to_pi(self.target_yaw - self.object_yaw()).abs()
    self.metrics["overlap"] = overlap[:, 0]
    self.metrics["final_success"] = at_goal.float()

  def _symmetric(self, bound: float, shape: tuple[int, ...]) -> torch.Tensor:
    return sample_uniform(-bound, bound, shape, device=self.device)

  def _sample_position(self, ranges: Any, count: int) -> torch.Tensor:
    limits = torch.tensor((ranges.x, ranges.y, ranges.z), device=self.device)
    return sample_uniform(*limits.unbind(-1), (count, 3), device=self.device)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    count = len(env_ids)
    origins = self._env.scene.env_origins[env_ids]
    position = self._sample_position(self.cfg.object_pose_range, count)
    target = self._sample_position(self.cfg.target_position_range, count)
    if self.cfg.goal_position_bias > 0.0:
      self.goal_position_bias[env_ids, :2] = self._symmetric(
        self.cfg.goal_position_bias, (count, 3)
      )[:, :2]
    if self.cfg.goal_yaw_bias > 0.0:
      self.goal_yaw_bias[env_ids] = self._symmetric(self.cfg.goal_yaw_bias, (count,))
    yaw = self._symmetric(math.pi, (count,))
    target_yaw = sample_uniform(
      *self.cfg.target_yaw_range, (count,), device=self.device
    )
    self.target_pos[env_ids] = target + origins
    self.target_yaw[env_ids] = target_yaw
    self._write_object(env_ids, position + origins, yaw)
    if self._near_object_start:
      offset = self._near_object_start.pad_positions(env_ids) - position[:, None, :2]
      gap = self.footprint.signed_distance(rotate(offset, -yaw[:, None]))
      self._near_object_start.place_arm(env_ids, gap)
    for marker in self._markers:
      self._write_marker(marker, env_ids, self.target_pos[env_ids, :2], target_yaw)

  def _goal_boxes(self, env_id: int) -> Iterator[tuple[float, ...]]:
    yaw = self.target_yaw[env_id]
    for center, half_extents in (CROSSBAR, STEM):
      x, y = self.target_pos[env_id, :2] + rotate(yaw.new_tensor(center), yaw)
      yield float(x), float(y), float(yaw), *half_extents


@dataclass(kw_only=True)
class PushTCommandCfg(PushingCommandCfg):
  target_yaw_range: tuple[float, float] = (-math.pi, math.pi)

  def build(self, env: ManagerBasedRlEnv) -> PushTCommand:
    return PushTCommand(self, env)


__all__ = ["PushTCommand", "PushTCommandCfg"]
