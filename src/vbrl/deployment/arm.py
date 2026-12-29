from __future__ import annotations

import time
from typing import Any

import numpy as np
import trossen_arm

from vbrl.asset_zoo.robots import WXAI

REST_POSE = np.zeros(7)
UPRIGHT_POSE = tuple(WXAI.home_joint_pos[joint] for joint in WXAI.arm_joints)
HOME_TOLERANCE = 0.10
LOWER_MARGIN = np.array([0.02] * 6 + [0.002])
UPPER_MARGIN = np.array([0.02] * 6 + [0.006])

D405_MASS = 0.11718
D405_COM = np.array([0.052321, 0.008151, 0.052651])
D405_INERTIA = np.array(
  [
    [5.519e-05, -1.27e-06, -7.39e-06],
    [-1.27e-06, 4.153e-05, -3.45e-06],
    [-7.39e-06, -3.45e-06, 4.694e-05],
  ]
)
END_EFFECTOR_FIELDS = (
  "finger_left",
  "finger_right",
  "offset_finger_left",
  "offset_finger_right",
  "pitch_circle_radius",
  "t_flange_tool",
)


def end_effector_with_d405() -> Any:
  standard = trossen_arm.StandardEndEffector.wxai_v0_base
  palm_com = np.array(standard.palm.origin_xyz)
  palm_mass = standard.palm.mass
  mass = palm_mass + D405_MASS
  com = (palm_mass * palm_com + D405_MASS * D405_COM) / mass
  inertia = np.array(standard.palm.inertia).reshape(3, 3) + D405_INERTIA
  for part_mass, part_com in ((palm_mass, palm_com), (D405_MASS, D405_COM)):
    offset = part_com - com
    inertia += part_mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))

  palm = trossen_arm.Link()
  palm.mass = mass
  palm.origin_xyz = com.tolist()
  palm.origin_rpy = list(standard.palm.origin_rpy)
  palm.inertia = inertia.ravel().tolist()
  end_effector = trossen_arm.EndEffector()
  for name in END_EFFECTOR_FIELDS:
    setattr(end_effector, name, getattr(standard, name))
  end_effector.palm = palm
  return end_effector


class TrossenArm:
  def __init__(self, ip: str, *, ramp_s: float = 0.05) -> None:
    self._driver = trossen_arm.TrossenArmDriver()
    self._driver.configure(
      trossen_arm.Model.wxai_v0, end_effector_with_d405(), ip, True
    )
    self._driver.set_motor_parameters(
      trossen_arm.StandardMotorParameters.wxai_v0_20260317
    )
    self._ramp_s = ramp_s
    limits = self._driver.get_joint_limits()
    self._low = np.array([limit.position_min for limit in limits]) + LOWER_MARGIN
    self._high = np.array([limit.position_max for limit in limits]) - UPPER_MARGIN

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    return (
      np.array(self._driver.get_all_positions()),
      np.array(self._driver.get_all_velocities()),
    )

  def move_to(self, pose: Any, *, seconds: float) -> None:
    pose = np.clip(pose, self._low, self._high)
    self._driver.set_all_modes(trossen_arm.Mode.position)
    self._driver.set_all_positions(pose.tolist(), seconds, True)

  def command(self, target: np.ndarray) -> np.ndarray:
    sent = np.clip(target, self._low, self._high)
    self._driver.set_all_positions(sent.tolist(), self._ramp_s, False)
    return sent

  def lift(self, *, seconds: float) -> None:
    self.move_to((*UPRIGHT_POSE, self.read()[0][-1]), seconds=seconds)

  def go_home(self, pose: np.ndarray, *, seconds: float) -> None:
    self.lift(seconds=seconds)
    self.move_to(pose, seconds=seconds)
    error = np.abs(pose - self.read()[0]).max()
    if error > HOME_TOLERANCE:
      raise RuntimeError(f"{error:.3f} rad from home, above {HOME_TOLERANCE}.")

  def park(self, *, seconds: float) -> None:
    self.lift(seconds=seconds)
    self.move_to(REST_POSE, seconds=seconds)
    time.sleep(0.3)
    self._driver.set_all_modes(trossen_arm.Mode.idle)
    time.sleep(0.1)
    self._driver.set_all_modes(trossen_arm.Mode.idle)

  def close(self) -> None:
    self._driver.cleanup()


__all__ = ["REST_POSE", "TrossenArm"]
