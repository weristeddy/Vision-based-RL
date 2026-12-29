from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.runners import DistillationRunner

POSE_DIM = 5
POSITION_DIM = 3


@dataclass
class VbrlOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
  evaluation_scenes: tuple[str, ...] = ()


class GoalYawNormalization(EmpiricalNormalization):
  def __init__(self, size: int, goal: slice) -> None:
    super().__init__(size)
    is_yaw = torch.zeros(size, dtype=torch.bool)
    for start in range(goal.start, goal.stop, POSE_DIM):
      is_yaw[start + POSITION_DIM : start + POSE_DIM] = True
    self.register_buffer("is_yaw", is_yaw, persistent=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.where(self.is_yaw, x, super().forward(x))


def keep_goal_yaw_unnormalized(model: nn.Module, env: Any, group: str) -> None:
  observations = env.unwrapped.observation_manager
  start = 0
  for name, (size,) in zip(
    observations.active_terms[group],
    observations.group_obs_term_dim[group],
    strict=True,
  ):
    if name == "target_pose":
      goal = slice(start, start + size)
      normalizer = GoalYawNormalization(model.obs_dim, goal)
      model.obs_normalizer = normalizer.to(env.device)
    start += size


def policy_metadata(env: Any, run_name: str, clip_actions: float) -> dict[str, Any]:
  env = env.unwrapped
  robot = env.scene["robot"]
  action = env.action_manager.get_term("joint_pos")
  return {
    "run_path": run_name,
    "joint_names": list(robot.joint_names),
    "default_joint_pos": robot.data.default_joint_pos[0].tolist(),
    "observation_names": env.observation_manager.active_terms["actor"],
    "action_type": "target",
    "action_scale": action.scale[0].tolist(),
    "target_low": action.low[0].tolist(),
    "target_high": action.high[0].tolist(),
    "absolute_joints": list(action.cfg.absolute_names),
    "clip_actions": clip_actions,
    "control_hz": 1.0 / env.step_dt,
    "ramp_s": action.cfg.ramp_s,
  }


class VbrlOnPolicyRunner(MjlabOnPolicyRunner):
  def __init__(
    self, env: Any, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
  ) -> None:
    super().__init__(env, train_cfg, log_dir, device)
    if "camera" in env.unwrapped.observation_manager.active_terms:
      policy = getattr(self.alg, "_raw_student", None) or self.alg._raw_actor
      keep_goal_yaw_unnormalized(policy, env, "actor")
      if hasattr(self.alg, "_raw_critic"):
        keep_goal_yaw_unnormalized(self.alg._raw_critic, env, "critic")

  def save(self, path: str, infos: dict | None = None) -> None:
    super().save(path, infos)
    directory, filename, onnx_path = self._get_export_paths(path)
    self.export_policy_to_onnx(str(directory), filename)
    metadata = policy_metadata(self.env, directory.name, self.cfg["clip_actions"])
    attach_metadata_to_onnx(str(onnx_path), metadata)


class VbrlDistillationRunner(VbrlOnPolicyRunner, DistillationRunner):
  def __init__(
    self, env: Any, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
  ) -> None:
    for name in ("student", "teacher"):
      model = train_cfg[name]
      unused = {key for key in ("cnn_cfg", "distribution_cfg") if model[key] is None}
      if model["rnn_type"] is None:
        unused |= {"rnn_type", "rnn_hidden_dim", "rnn_num_layers"}
      train_cfg[name] = {k: v for k, v in model.items() if k not in unused}
    super().__init__(env, train_cfg, log_dir, device)


__all__ = [
  "GoalYawNormalization",
  "VbrlDistillationRunner",
  "VbrlOnPolicyRunner",
  "VbrlOnPolicyRunnerCfg",
  "policy_metadata",
]
