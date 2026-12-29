from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from vbrl.paths import REPO_ROOT

RIG_FILE = REPO_ROOT / "configs/deployment/rig.yaml"
POLICY_ROOT = REPO_ROOT / "ckpts/deployment"
DATA_ROOT = REPO_ROOT / "artifacts/real_eval"

STREAM = (424, 240)
STREAM_FPS = 60
CROP = 224
STILL = (1280, 720)

TABLE_GOAL = {"x": (0.2, 0.5), "y": (-0.2, 0.2), "yaw": (-math.pi, math.pi)}
HINGE = (-math.radians(95.0), math.radians(95.0))
GOAL_RANGES = {
  "lift_cube": {"x": (0.3, 0.5), "y": (-0.2, 0.2), "z": (0.2, 0.4)},
  "push_t": TABLE_GOAL,
  "push_chain": {**TABLE_GOAL, "hinge_1": HINGE, "hinge_2": HINGE},
}


@dataclass(frozen=True)
class CameraCfg:
  serial: str
  exposure_us: float
  gain: float
  white_balance_k: float


@dataclass(frozen=True)
class ControlCfg:
  control_hz: float
  ramp_s: float
  action_gain: float | tuple[float, ...] = 1.0
  action_smoothing: float = 1.0
  max_action: float = 6.0
  home_seconds: float = 3.0


@dataclass(frozen=True)
class RigCfg:
  arm_ip: str
  cameras: dict[str, CameraCfg]
  control: ControlCfg


@dataclass(frozen=True)
class TaskCfg:
  task: str
  camera: str
  steps: int
  runs: int
  policies: dict[str, str]
  rig: RigCfg
  goals: list[list[float]] = field(default_factory=list)

  @property
  def folder(self) -> Path:
    return DATA_ROOT / self.task

  @property
  def control(self) -> ControlCfg:
    return self.rig.control

  def with_control(self, **changes: object) -> TaskCfg:
    control = replace(self.control, **changes)
    return replace(self, rig=replace(self.rig, control=control))

  def onnx_file(self, policy: str) -> Path:
    if policy not in self.policies:
      raise ValueError(f"No policy {policy!r}; choose from {list(self.policies)}.")
    return POLICY_ROOT / self.task / f"{policy}.onnx"

  def goal_file(self, number: int) -> Path:
    return self.folder / f"goal{number}" / "goal.json"

  def goal(self, value: str) -> list[float]:
    if "," in value:
      goal = [float(v) for v in value.split(",")]
    elif value.endswith(".json"):
      goal = json.loads(Path(value).read_text())["goal"]
    elif self.goals:
      goal = self.goals[int(value) - 1]
    else:
      goal = json.loads(self.goal_file(int(value)).read_text())["goal"]
    check_goal(self.task, goal)
    return goal


def check_goal(task: str, goal: list[float]) -> None:
  ranges = GOAL_RANGES[task]
  if len(goal) != len(ranges):
    raise ValueError(f"A {task} goal is {', '.join(ranges)}; got {goal}.")
  for (name, (low, high)), value in zip(ranges.items(), goal, strict=True):
    if not low <= value <= high:
      raise ValueError(
        f"Goal {name}={value} is outside the training range [{low:.2f}, {high:.2f}]."
      )


def load_rig(path: Path = RIG_FILE) -> RigCfg:
  rig = yaml.safe_load(path.read_text())
  return RigCfg(
    arm_ip=rig["arm_ip"],
    cameras={name: CameraCfg(**camera) for name, camera in rig["cameras"].items()},
    control=ControlCfg(**rig["control"]),
  )


def load_task(path: Path) -> TaskCfg:
  return TaskCfg(**yaml.safe_load(path.read_text()), rig=load_rig())


__all__ = [
  "CROP",
  "GOAL_RANGES",
  "STILL",
  "STREAM",
  "STREAM_FPS",
  "CameraCfg",
  "ControlCfg",
  "RigCfg",
  "TaskCfg",
  "check_goal",
  "load_rig",
  "load_task",
]
