from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import sample_uniform, wrap_to_pi

from vbrl.tasks.utils.geometry import yaw_from_quat
from vbrl.tasks.utils.pushing_command import PushingCommand, PushingCommandCfg

from ..geometry import (
  LINK_HALF_HEIGHT,
  ChainOverlap,
  LinkOverlap,
  center_link,
  chain_from_pose,
  chain_signed_distance,
  gap_to_boxes,
  half_extents,
  landmark_errors,
  reversed_links,
  self_gap,
)
from ..goal_marker import SIDES, side_strips

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

HINGE_RANGE = math.radians(95.0)
MIN_LINK_GAP_M = 0.005
ROBOT_CLEARANCE_M = 0.02
SAMPLING_ATTEMPTS = 32


class PushChainCommand(PushingCommand):
  cfg: PushChainCommandCfg
  object_half_height = LINK_HALF_HEIGHT

  def __init__(self, cfg: PushChainCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    links = range(cfg.num_links)
    hinges = range(cfg.num_links - 1)
    self._robot = env.scene["robot"]
    self._ee_site = self._robot.find_sites(cfg.ee_site)[0][0]
    self._robot_boxes = self._robot_footprint()
    self.link_ids = self.object.find_bodies(
      [f"push_chain_link{i}" for i in links], preserve_order=True
    )[0]
    self._hinge_ids = torch.tensor(
      self.object.find_joints(
        [f"push_chain_hinge{i}" for i in hinges], preserve_order=True
      )[0],
      device=self.device,
    )
    self.target_hinges = torch.zeros(self.num_envs, len(hinges), device=self.device)
    self.target_links = torch.zeros(self.num_envs, len(links), 3, device=self.device)
    self.observed_links = self.target_links.clone()
    self.chain_success = torch.zeros(self.num_envs, device=self.device)
    self._link_overlap = LinkOverlap(cfg.num_links, self.device)
    self._chain_overlap = ChainOverlap(cfg.num_links, self.device)
    self._goal_pixels, self._goal_counted = self._chain_overlap.goal_pixels(
      self.target_links
    )
    if self._markers:
      env.sim.expand_model_fields(("geom_pos", "geom_size"))
      self._side_geoms = torch.stack(
        [
          marker.indexing.geom_ids[
            marker.find_geoms(tuple(SIDES), preserve_order=True)[0]
          ]
          for marker in self._markers
        ]
      )
    self._error_names = (
      "middle_position_error",
      "middle_yaw_error",
      *(f"hinge{i}_error" for i in hinges),
    )
    self._add_metrics(
      *(f"link{i}_overlap" for i in links),
      "min_link_overlap",
      *self._error_names,
      "max_landmark_error_m",
      "tcp_distance",
      "chain_overlap",
      "chain_final_success",
      "chain_success",
    )

  def _robot_footprint(self) -> torch.Tensor:
    model = self._env.sim.mj_model
    data = mujoco.MjData(model)
    home = self._robot.data.default_joint_pos[0].tolist()
    for name, position in zip(self._robot.joint_names, home, strict=True):
      data.joint(f"robot/{name}").qpos = position
    mujoco.mj_kinematics(model, data)
    top = 2.0 * LINK_HALF_HEIGHT + ROBOT_CLEARANCE_M
    boxes = []
    for geom in range(model.ngeom):
      body = model.body(model.geom_bodyid[geom]).name
      collides = model.geom_contype[geom] or model.geom_conaffinity[geom]
      if not body.startswith("robot/") or not collides:
        continue
      rotation = data.geom_xmat[geom].reshape(3, 3)
      center = data.geom_xpos[geom] + rotation @ model.geom_aabb[geom, :3]
      half = np.abs(rotation) @ model.geom_aabb[geom, 3:]
      if center[2] - half[2] < top:
        boxes.append((*center[:2], *half[:2]))
    return torch.tensor(boxes, dtype=torch.float, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return torch.cat(
      (self.target_pos[:, :2], self.target_yaw[:, None], self.target_hinges), dim=-1
    )

  def chain_links(self) -> torch.Tensor:
    data = self.object.data
    yaw = yaw_from_quat(data.body_link_quat_w[:, self.link_ids].flatten(0, 1))
    position = data.body_link_pos_w[:, self.link_ids, :2]
    return torch.cat((position, yaw.view(*position.shape[:2], 1)), dim=-1)

  def landmark_distance(self) -> torch.Tensor:
    return landmark_errors(self.chain_links(), self.target_links).amin(-1)

  def goal_errors(self) -> torch.Tensor:
    links = self.chain_links()
    backwards = landmark_errors(links, self.target_links).argmin(-1).bool()[:, None]
    goal = torch.where(
      backwards[..., None], reversed_links(self.target_links), self.target_links
    )
    goal_hinges = torch.where(
      backwards, -self.target_hinges.flip(-1), self.target_hinges
    )
    offset = (goal - links)[:, center_link(self.cfg.num_links)]
    hinges = self.object.data.joint_pos[:, self._hinge_ids]
    return torch.cat(
      (offset[:, :2], wrap_to_pi(offset[:, 2:]), goal_hinges - hinges), dim=-1
    )

  def tcp_distance(self) -> torch.Tensor:
    tcp = self._robot.data.site_pos_w[:, self._ee_site]
    height = tcp[:, 2] - self.object.data.root_link_pos_w[:, 2]
    outline = chain_signed_distance(tcp[:, :2], self.chain_links()).abs()
    return torch.hypot(outline, height)

  def _compute_overlap(self) -> torch.Tensor:
    return self._link_overlap(self.chain_links(), self.target_links)

  def _record(self, overlap: torch.Tensor, at_goal: torch.Tensor) -> None:
    for link in range(self.cfg.num_links):
      self.metrics[f"link{link}_overlap"] = overlap[:, link]
    self.metrics["min_link_overlap"] = overlap.amin(-1)

  def _update_metrics(self) -> None:
    super()._update_metrics()
    errors = self.goal_errors()
    position = torch.linalg.vector_norm(errors[:, :2], dim=-1, keepdim=True)
    errors = torch.cat((position, errors[:, 2:].abs()), dim=-1)
    self.metrics |= zip(self._error_names, errors.unbind(-1), strict=True)
    self.metrics["max_landmark_error_m"] = self.landmark_distance()
    self.metrics["tcp_distance"] = self.tcp_distance()
    overlap = self._chain_overlap.coverage(
      self.chain_links(), self._goal_pixels, self._goal_counted
    )
    success = (overlap >= self.cfg.success_threshold).float()
    self.chain_success = torch.maximum(self.chain_success, success)
    self.metrics["chain_overlap"] = overlap
    self.metrics["chain_final_success"] = success
    self.metrics["chain_success"] = self.chain_success

  def sample_chains(self, count: int) -> torch.Tensor:
    ranges = self.cfg.object_pose_range
    hinges = ((-HINGE_RANGE, HINGE_RANGE),) * (self.cfg.num_links - 1)
    limits = torch.tensor((ranges.x, ranges.y, ranges.yaw, *hinges), device=self.device)
    samples = sample_uniform(
      *limits.unbind(-1), (count, SAMPLING_ATTEMPTS, len(limits)), self.device
    )
    links = chain_from_pose(samples)
    valid = (self_gap(links) >= MIN_LINK_GAP_M) & (
      gap_to_boxes(links, self._robot_boxes) >= ROBOT_CLEARANCE_M
    )
    first_valid = valid.int().argmax(-1)
    chosen = samples[torch.arange(count, device=self.device), first_valid]
    straight = limits.mean(-1)
    straight = torch.cat((straight[:2].expand(count, 2), chosen[:, 2:3]), dim=-1)
    straight = torch.cat((straight, torch.zeros_like(chosen[:, 3:])), dim=-1)
    return torch.where(valid.any(-1)[:, None], chosen, straight)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    self.chain_success[env_ids] = 0.0
    chain = self.sample_chains(len(env_ids))
    self._write_chain(env_ids, chain)
    self._write_goal(env_ids, self.sample_chains(len(env_ids)))
    if self._near_object_start:
      pads = self._near_object_start.pad_positions(env_ids)
      gap = chain_signed_distance(pads, chain_from_pose(chain)[:, None], pins=True)
      self._near_object_start.place_arm(env_ids, gap)

  def _write_chain(self, env_ids: torch.Tensor, chain: torch.Tensor) -> None:
    root = chain_from_pose(chain)[:, center_link(self.cfg.num_links)]
    height = torch.full_like(root[:, :1], self.cfg.object_pose_range.z[0])
    position = torch.cat((root[:, :2], height), dim=-1)
    origins = self._env.scene.env_origins[env_ids]
    self._write_object(env_ids, position + origins, root[:, 2])
    self.object.write_joint_state_to_sim(
      chain[:, 3:],
      torch.zeros_like(chain[:, 3:]),
      joint_ids=self._hinge_ids,
      env_ids=env_ids,
    )

  def _write_goal(self, env_ids: torch.Tensor, goal: torch.Tensor) -> None:
    count = len(env_ids)
    origins = self._env.scene.env_origins[env_ids]
    goal[:, :2] += origins[:, :2]
    height = origins[:, 2:] + LINK_HALF_HEIGHT
    self.target_pos[env_ids] = torch.cat((goal[:, :2], height), dim=-1)
    self.target_yaw[env_ids] = goal[:, 2]
    self.target_hinges[env_ids] = goal[:, 3:]
    links = chain_from_pose(goal)
    self.target_links[env_ids] = links
    self._goal_pixels[env_ids], self._goal_counted[env_ids] = (
      self._chain_overlap.goal_pixels(links)
    )
    bias = torch.zeros_like(goal)
    shift, turn = self.cfg.goal_position_bias, self.cfg.goal_yaw_bias
    bias[:, :2] = sample_uniform(-shift, shift, (count, 2), self.device)
    bias[:, 2:3] = sample_uniform(-turn, turn, (count, 1), self.device)
    self.observed_links[env_ids] = chain_from_pose(goal + bias)
    if not self._markers:
      return
    for link, marker in enumerate(self._markers):
      self._write_marker(marker, env_ids, links[:, link, :2], links[:, link, 2])
    strips = side_strips(goal[:, 3:])
    model, worlds = self._env.sim.model, env_ids[:, None, None]
    model.geom_pos[worlds, self._side_geoms, 0] = strips[..., 0]
    model.geom_size[worlds, self._side_geoms, 0] = strips[..., 1]

  def _goal_boxes(self, env_id: int) -> Iterator[tuple[float, ...]]:
    links = self.target_links[env_id].tolist()
    for pose, half in zip(links, half_extents(self.cfg.num_links), strict=True):
      yield *pose, *half


@dataclass(kw_only=True)
class PushChainCommandCfg(PushingCommandCfg):
  num_links: int
  ee_site: str

  def build(self, env: ManagerBasedRlEnv) -> PushChainCommand:
    return PushChainCommand(self, env)


__all__ = ["PushChainCommand", "PushChainCommandCfg"]
