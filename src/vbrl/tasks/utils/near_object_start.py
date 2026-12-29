from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

ARM_JOINTS = tuple(f"robot/joint_{i}" for i in range(6))
PADS = ("robot/gripper_left_pad", "robot/gripper_right_pad")
PAD_X = np.arange(0.13, 0.58, 0.01)
PAD_Y = np.arange(-0.27, 0.28, 0.01)
PAD_HALF_HEIGHT = 0.008
GRIPPER_YAWS = np.linspace(0.0, np.pi, 4, endpoint=False)
ABOVE_TILT = math.radians(25.0)
SAMPLING_FLOOR = 0.05
SUCCESS_RATE = 0.01


@dataclass(frozen=True)
class Start:
  pad_height: float
  gap: tuple[float, float]
  tilt: float


def start_types(object_half_height: float) -> tuple[tuple[Start, ...], ...]:
  above = 2 * object_half_height + PAD_HALF_HEIGHT
  return (
    (Start(object_half_height, (0.02, 0.04), 0.0),),
    (
      Start(above + 0.003, (-1.0, 0.03), ABOVE_TILT),
      Start(above + 0.03, (-1.0, 0.05), ABOVE_TILT),
    ),
  )


def gripper_rotation(yaw: float, tilt: float) -> np.ndarray:
  down = np.array([0.0, 0.0, -1.0])
  across = np.array([np.cos(yaw), np.sin(yaw), 0.0])
  pointing = np.cos(tilt) * down + np.sin(tilt) * np.cross(down, across)
  return np.column_stack((pointing, across, np.cross(pointing, across)))


class ArmIk:
  def __init__(self, model: mujoco.MjModel, home: np.ndarray, limits: np.ndarray):
    self.model, self.data = model, mujoco.MjData(model)
    self.home, self.limits = home, limits
    joints = [model.joint(name).id for name in ARM_JOINTS]
    self.qpos, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    self.site = model.site("robot/ee_site").id
    self.table = model.geom("table/table_top").id
    pads = [model.geom(name).id for name in PADS]
    self._forward(home)
    data = self.data
    self.base = data.xpos[model.body("robot/base_link").id].copy()
    self.table_top = data.geom_xpos[self.table, 2] + model.geom_size[self.table, 2]
    pad_offset = data.geom_xpos[pads].mean(0) - data.site_xpos[self.site]
    self.pad_in_site = data.site_xmat[self.site].reshape(3, 3).T @ pad_offset

  def _forward(self, q: np.ndarray) -> None:
    self.data.qpos[self.qpos] = q
    mujoco.mj_forward(self.model, self.data)

  def _touches_table(self, q: np.ndarray) -> bool:
    self._forward(q)
    return any(
      self.table in (c.geom1, c.geom2)
      and self.model.geom(c.geom1 + c.geom2 - self.table).name.startswith("robot/")
      for c in self.data.contact[: self.data.ncon]
    )

  def _solve(
    self, q: np.ndarray, position: np.ndarray, rotation: np.ndarray
  ) -> np.ndarray | None:
    model, data = self.model, self.data
    jac = np.zeros((6, model.nv))
    for _ in range(60):
      data.qpos[self.qpos] = q
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)
      current = data.site_xmat[self.site].reshape(3, 3)
      shift = position - data.site_xpos[self.site]
      turn = 0.5 * np.cross(current.T, rotation.T).sum(0)
      if np.linalg.norm(shift) < 2e-3 and np.linalg.norm(turn) < 0.035:
        return q
      mujoco.mj_jacSite(model, data, jac[:3], jac[3:], self.site)
      arm = jac[:, self.dofs]
      error = np.concatenate((shift, turn))
      step = arm.T @ np.linalg.solve(arm @ arm.T + 1e-4 * np.eye(6), error)
      q = np.clip(q + step, *self.limits.T)
    return None

  def joint_table(self, start: Start) -> np.ndarray:
    tilts = sorted({0.0, start.tilt, -start.tilt})
    rotations = [gripper_rotation(yaw, tilt) for yaw in GRIPPER_YAWS for tilt in tilts]
    table = np.full((len(PAD_X), len(PAD_Y), len(rotations), 6), np.nan)
    warm = np.tile(self.home, (len(rotations), 1))
    height = self.table_top + start.pad_height
    for i, x in enumerate(PAD_X):
      row = range(len(PAD_Y))
      for j in row if i % 2 == 0 else reversed(row):
        pad = np.array([self.base[0] + x, self.base[1] + PAD_Y[j], height])
        for k, rotation in enumerate(rotations):
          q = self._solve(warm[k].copy(), pad - rotation @ self.pad_in_site, rotation)
          if q is not None and not self._touches_table(q):
            table[i, j, k] = warm[k] = q
    return table.reshape(-1, len(rotations), 6)


class NearObjectStart:
  def __init__(self, env: ManagerBasedRlEnv, object_half_height: float) -> None:
    print("[INFO] Solving arm poses near the object (takes a few minutes).")
    self._env = env
    self._robot = env.scene["robot"]
    types = start_types(object_half_height)
    self._starts = [start for starts in types for start in starts]
    sizes = torch.tensor([len(starts) for starts in types], device=env.device)
    self._type_sizes, self._type_offsets = sizes, sizes.cumsum(0) - sizes
    data = self._robot.data
    ik = ArmIk(
      env.sim.mj_model,
      data.default_joint_pos[0, :6].cpu().numpy(),
      data.soft_joint_pos_limits[0, :6].cpu().numpy(),
    )
    self._joint_tables = [
      torch.tensor(ik.joint_table(start), dtype=torch.float, device=env.device)
      for start in self._starts
    ]
    grid = np.stack(np.meshgrid(PAD_X, PAD_Y, indexing="ij"), axis=-1).reshape(-1, 2)
    self._pads = torch.tensor(grid, dtype=torch.float, device=env.device)
    self._type = torch.full((env.num_envs,), -1, device=env.device)
    self._type_success = torch.full((len(types) + 1,), 0.5, device=env.device)

  def record_success(self, env_ids: torch.Tensor, success: torch.Tensor) -> None:
    types = self._type[env_ids]
    started = types >= 0
    types, success = types[started], success[started].float()
    length = len(self._type_success)
    count = torch.bincount(types, minlength=length)
    mean = torch.bincount(types, weights=success, minlength=length)
    mean = mean / count.clamp_min(1)
    keep = (1.0 - SUCCESS_RATE) ** count
    self._type_success = keep * self._type_success + (1.0 - keep) * mean

  def pad_positions(self, env_ids: torch.Tensor) -> torch.Tensor:
    base = self._robot.data.default_root_state[env_ids, :2]
    return base[:, None] + self._pads

  def _draw(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    p = self._type_success
    weights = SAMPLING_FLOOR + torch.sqrt(p * (1.0 - p))
    types = torch.multinomial(weights, count, replacement=True)
    within = torch.rand(count, device=types.device) * self._type_sizes[types - 1]
    starts = self._type_offsets[types - 1] + within.long()
    return types, torch.where(types > 0, starts, -1)

  def place_arm(self, env_ids: torch.Tensor, pad_gap: torch.Tensor) -> None:
    types, starts = self._draw(len(env_ids))
    joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
    for index, (start, table) in enumerate(
      zip(self._starts, self._joint_tables, strict=True)
    ):
      low, high = start.gap
      reachable = ~table[..., 0].isnan()
      candidates = (pad_gap >= low) & (pad_gap <= high) & reachable.any(1)
      chosen = (starts == index) & candidates.any(1)
      types[(starts == index) & ~chosen] = 0
      if not chosen.any():
        continue
      pad = torch.multinomial(candidates[chosen].float(), 1).squeeze(1)
      rotation = torch.multinomial(reachable[pad].float(), 1).squeeze(1)
      joint_pos[chosen, :6] = table[pad, rotation]
    self._type[env_ids] = types
    moved = types > 0
    if not moved.any():
      return
    ids, joint_pos = env_ids[moved], joint_pos[moved]
    self._robot.write_joint_state_to_sim(
      joint_pos, torch.zeros_like(joint_pos), env_ids=ids
    )
    self._env.action_manager.get_term("joint_pos").reset(ids)


__all__ = ["NearObjectStart"]
