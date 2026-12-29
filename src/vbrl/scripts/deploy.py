from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import tyro

from vbrl.deployment.arm import TrossenArm
from vbrl.deployment.camera import RealSenseCamera
from vbrl.deployment.config import load_task
from vbrl.deployment.keyboard import ArrowKeys
from vbrl.deployment.loop import execute, report
from vbrl.deployment.policy import load_policy


def hold() -> None:
  print("At home; Ctrl-C parks the arm.")
  try:
    while True:
      time.sleep(0.1)
  except KeyboardInterrupt:
    print()


def deploy(
  task: tyro.conf.Positional[Path],
  policy: str | None = None,
  goal: str | None = None,
  max_steps: int | None = None,
  dry_run: bool = False,
  keyboard_goal: bool = True,
  log: Path | None = None,
  record_other: bool = False,
  action_gain: tuple[float, ...] | None = None,
  action_smoothing: float | None = None,
  home: bool = False,
  park: bool = False,
) -> None:
  cfg = load_task(task)
  if action_gain:
    cfg = cfg.with_control(action_gain=action_gain)
  if action_smoothing:
    cfg = cfg.with_control(action_smoothing=action_smoothing)
  control = cfg.control
  if park:
    arm = TrossenArm(cfg.rig.arm_ip)
    arm.park(seconds=control.home_seconds)
    arm.close()
    return
  if goal is None and cfg.task != "push_chain" and not home:
    raise SystemExit(f"{cfg.task} needs --goal.")

  goal_pose = cfg.goal(goal) if goal else []
  name = policy or next(iter(cfg.policies))
  loaded = load_policy(cfg.onnx_file(name), goal_pose, control)
  arm = TrossenArm(cfg.rig.arm_ip, ramp_s=control.ramp_s)
  cameras: dict[str, RealSenseCamera] = {}
  trace: dict[str, np.ndarray] = {}
  try:
    arm.go_home(loaded.home_pose, seconds=control.home_seconds)
    if home:
      hold()
    else:
      print(f"{name} from {loaded.source_run}, goal {goal_pose}")
      for view, camera_cfg in cfg.rig.cameras.items():
        if view == cfg.camera or record_other:
          cameras[view] = RealSenseCamera(camera_cfg)
      loaded.warm_up(*arm.read(), cameras[cfg.camera].frame()[0])
      with ArrowKeys() as keys:
        trace = execute(
          arm,
          loaded,
          cameras,
          cfg.camera,
          control,
          steps=max_steps,
          dry_run=dry_run,
          keys=keys if keyboard_goal and cfg.task == "lift_cube" else None,
        )
  finally:
    for camera in cameras.values():
      camera.close()
    arm.park(seconds=control.home_seconds)
    arm.close()

  report(trace, loaded)
  if log and trace:
    log.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(log, goal=loaded.goal, **trace)
    print(f"Wrote {log}")


def main() -> None:
  tyro.cli(deploy, prog="vbrl-deploy")


if __name__ == "__main__":
  main()
