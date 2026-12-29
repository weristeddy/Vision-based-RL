from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from vbrl.asset_zoo.robots import WXAI
from vbrl.deployment.config import ControlCfg

JOINTS = (*WXAI.arm_joints, WXAI.gripper_joint)
PUSH_TARGET_Z = 0.007


class Kinematics:
  def __init__(self) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(WXAI.xml))
    self.data = mujoco.MjData(self.model)
    self.ee = self.data.site(WXAI.ee_site)

  def ee_pose(self, joint_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    self.data.qpos[: len(joint_pos)] = joint_pos
    mujoco.mj_kinematics(self.model, self.data)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, self.ee.xmat)
    return self.ee.xpos.copy(), quat


def _numbers(text: str) -> np.ndarray:
  return np.array([float(value) for value in text.split(",")])


def _both_fingers(measured: np.ndarray) -> np.ndarray:
  return np.append(measured, measured[-1])


class Policy:
  def __init__(self, session: Any, goal: list[float], control: ControlCfg) -> None:
    metadata = session.get_modelmeta().custom_metadata_map
    for name in ("control_hz", "ramp_s"):
      if not np.isclose(float(metadata[name]), getattr(control, name)):
        raise ValueError(
          f"The policy was trained with {name}={metadata[name]}, "
          f"rig.yaml sets {getattr(control, name)}."
        )
    self.session = session
    self.goal = np.array(goal, dtype=float)
    self.gain = np.array(control.action_gain)
    self.smoothing = control.action_smoothing

    default = dict(
      zip(
        metadata["joint_names"].split(","),
        _numbers(metadata["default_joint_pos"]),
        strict=True,
      )
    )
    self.home_pose = np.array([default[joint] for joint in JOINTS])
    self.source_run = metadata["run_path"]
    self.observations = metadata["observation_names"].split(",")
    self.scale = _numbers(metadata["action_scale"])
    self.low = _numbers(metadata["target_low"])
    self.high = _numbers(metadata["target_high"])
    self.clip = float(metadata["clip_actions"])
    self.has_gripper = metadata["absolute_joints"] == WXAI.gripper_joint

    self.kinematics = Kinematics()
    self.target = self.home_pose.copy()
    self.action = np.zeros(len(self.scale))
    self.network_action = np.zeros(len(self.scale))
    self.goal_distance = np.inf

  def observe(
    self, joint_pos: np.ndarray, joint_vel: np.ndarray, image: np.ndarray
  ) -> dict[str, np.ndarray]:
    position = _both_fingers(joint_pos)
    ee_pos, ee_quat = self.kinematics.ee_pose(position)
    terms = {
      "qpos": position,
      "qvel": _both_fingers(joint_vel),
      "target_qpos": self.target[: len(self.scale)],
      "tcp_pose": np.concatenate((ee_pos, ee_quat)),
    }
    if "goal_position" in self.observations:
      to_goal, inverse = np.empty(3), np.empty(4)
      mujoco.mju_negQuat(inverse, ee_quat)
      mujoco.mju_rotVecQuat(to_goal, self.goal - ee_pos, inverse)
      terms["goal_position"] = to_goal
      self.goal_distance = float(np.linalg.norm(to_goal))
    if "target_pose" in self.observations:
      x, y, yaw = self.goal
      terms["target_pose"] = np.array([x, y, PUSH_TARGET_Z, np.sin(yaw), np.cos(yaw)])
    observation = np.concatenate([terms[name] for name in self.observations])
    return {
      "obs": observation.astype(np.float32)[None],
      "camera": image.transpose(2, 0, 1).astype(np.float32)[None] / 255.0,
    }

  def infer(self, observation: dict[str, np.ndarray]) -> np.ndarray:
    return self.session.run(None, observation)[0][0]

  def warm_up(
    self, joint_pos: np.ndarray, joint_vel: np.ndarray, image: np.ndarray
  ) -> None:
    self.target = np.array(joint_pos)
    self.action = np.zeros(len(self.scale))
    for _ in range(5):
      self.infer(self.observe(joint_pos, joint_vel, image))

  def act(
    self, joint_pos: np.ndarray, joint_vel: np.ndarray, image: np.ndarray
  ) -> np.ndarray:
    self.network_action = self.infer(self.observe(joint_pos, joint_vel, image))
    action = self.gain * np.clip(self.network_action, -self.clip, self.clip)
    self.action = self.smoothing * action + (1.0 - self.smoothing) * self.action
    return self.joint_targets(self.action)

  def joint_targets(self, action: np.ndarray) -> np.ndarray:
    count = len(action)
    target = self.home_pose.copy()
    target[:count] = self.target[:count] + self.scale * action
    if self.has_gripper:
      opening = (np.clip(action[-1], -1.0, 1.0) + 1.0) / 2.0
      target[-1] = self.low[-1] + opening * (self.high[-1] - self.low[-1])
    target[:count] = np.clip(target[:count], self.low, self.high)
    self.target = target
    return target


def load_policy(path: Path, goal: list[float], control: ControlCfg) -> Policy:
  import onnxruntime

  if not path.is_file():
    raise FileNotFoundError(
      f"{path} is missing; run python -m vbrl.deployment.fetch_policies."
    )
  providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
  return Policy(onnxruntime.InferenceSession(path, providers=providers), goal, control)


__all__ = ["JOINTS", "Kinematics", "Policy", "load_policy"]
