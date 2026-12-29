from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from vbrl.deployment.config import ControlCfg
from vbrl.deployment.keyboard import ArrowKeys, move_goal
from vbrl.deployment.policy import Policy

if TYPE_CHECKING:
  from vbrl.deployment.arm import TrossenArm

EMPTY_GRIPPER = 0.004


def execute(
  arm: TrossenArm,
  policy: Policy,
  cameras: dict[str, Any],
  view: str,
  control: ControlCfg,
  *,
  steps: int | None = None,
  dry_run: bool = False,
  keys: ArrowKeys | None = None,
) -> dict[str, np.ndarray]:
  rows: list[dict[str, Any]] = []
  period = 1.0 / control.control_hz
  started = deadline = time.perf_counter()
  try:
    while steps is None or len(rows) < steps:
      if keys and (typed := keys.read()):
        policy.goal = move_goal(policy.goal, typed)
        print(f"goal {policy.goal.round(3).tolist()}")

      joint_pos, joint_vel = arm.read()
      frames = {name: camera.frame() for name, camera in cameras.items()}
      picked = time.perf_counter()
      image, camera_age_ms = frames[view]
      target = policy.act(joint_pos, joint_vel, image)
      largest = np.abs(policy.network_action[:6]).max()
      if largest > control.max_action:
        raise RuntimeError(f"Action {largest:.1f} exceeds {control.max_action}.")
      sent = target if dry_run else arm.command(target)

      closing = policy.has_gripper and policy.action[-1] < 0.0
      rows.append(
        {
          "action": policy.action,
          "network": policy.network_action,
          "joint_pos": joint_pos,
          "joint_vel": joint_vel,
          "target": target,
          "sent": sent,
          "time": picked - started,
          "camera_age_ms": camera_age_ms,
          "compute_ms": (time.perf_counter() - picked) * 1000.0,
          "holding": bool(closing and joint_pos[-1] > EMPTY_GRIPPER),
          "goal_distance": policy.goal_distance,
          **{f"{name}_frames": frame for name, (frame, _) in frames.items()},
        }
      )
      deadline = max(deadline + period, time.perf_counter())
      time.sleep(max(0.0, deadline - time.perf_counter()))
  except KeyboardInterrupt:
    print("\nInterrupted.")
  names = rows[0] if rows else ()
  return {name: np.array([row[name] for row in rows]) for name in names}


def report(trace: dict[str, np.ndarray], policy: Policy) -> None:
  if not trace:
    return
  time_s, age, compute = trace["time"], trace["camera_age_ms"], trace["compute_ms"]
  clipped = (np.abs(trace["network"][:, :6]) >= policy.clip).any(axis=1).mean()
  print(
    f"{len(time_s)} steps in {time_s[-1]:.1f} s, {clipped:.0%} with a clipped action"
  )
  print(f"camera age {np.median(age):.0f} ms, compute {np.median(compute):.0f} ms")
  if policy.has_gripper:
    held = trace["goal_distance"][trace["holding"]]
    closest = f"{held.min():.3f} m from the goal" if len(held) else "never"
    print(f"cube held: {closest}")


__all__ = ["execute", "report"]
