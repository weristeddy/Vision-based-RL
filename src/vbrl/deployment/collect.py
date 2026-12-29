from __future__ import annotations

import csv
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from vbrl.deployment.arm import TrossenArm
from vbrl.deployment.camera import RealSenseCamera, still
from vbrl.deployment.config import TaskCfg, load_task
from vbrl.deployment.loop import execute, report
from vbrl.deployment.policy import Policy, load_policy
from vbrl.rig.measure import Measurement, write_image
from vbrl.rig.view import ExternalView

OVERLAP_SUCCESS = 0.90
LIFT_SUCCESS_M = 0.05


def stills(cfg: TaskCfg) -> dict[str, np.ndarray]:
  return {name: still(camera) for name, camera in cfg.rig.cameras.items()}


def measure_goal(arm: TrossenArm, cfg: TaskCfg, number: int) -> list[float]:
  path = cfg.goal_file(number)
  if not path.is_file():
    name = next(iter(cfg.policies))
    policy = load_policy(cfg.onnx_file(name), [], cfg.control)
    arm.go_home(policy.home_pose, seconds=cfg.control.home_seconds)
    input("Take the object off the table, then Enter to measure the goal outline.")
    image = still(cfg.rig.cameras["external"])
    fit = Measurement(ExternalView.load(), cfg.task).goal(image)
    print(f"goal {np.round(fit.pose, 4)}  IoU {fit.iou:.3f}")
    if not fit.reliable:
      raise SystemExit("Unreliable goal fit: clear the view or correct the exposure.")
    write_image(path.with_name("goal_external.png"), image)
    path.write_text(json.dumps({"goal": fit.pose, "iou": fit.iou}, indent=2) + "\n")
  return cfg.goal(str(number))


def run_episode(
  arm: TrossenArm, policy: Policy, cfg: TaskCfg
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
  seconds = cfg.control.home_seconds
  arm.go_home(policy.home_pose, seconds=seconds)
  images = {"start": stills(cfg)}
  cameras = {name: RealSenseCamera(c) for name, c in cfg.rig.cameras.items()}
  policy.warm_up(*arm.read(), cameras[cfg.camera].frame()[0])
  trace = execute(arm, policy, cameras, cfg.camera, cfg.control, steps=cfg.steps)
  for camera in cameras.values():
    camera.close()
  arm.go_home(policy.home_pose, seconds=seconds)
  images["end"] = stills(cfg)
  return trace, images


def score(
  cfg: TaskCfg, trace: dict[str, np.ndarray], images: Any, goal: list[float]
) -> dict[str, Any]:
  stopped = len(trace["time"]) < cfg.steps
  if cfg.task == "lift_cube":
    holding, error = bool(trace["holding"][-1]), float(trace["goal_distance"][-1])
    success = holding and error < LIFT_SUCCESS_M
    measured = {"holding": holding, "tcp_goal_error_m": error}
  else:
    measurement = Measurement(ExternalView.load(), cfg.task)
    measured = {}
    for moment in ("start", "end"):
      fit = measurement.object(images[moment]["external"])
      measured[f"{moment}_pose"] = fit.pose
      measured[f"{moment}_overlap"] = measurement.overlap(fit.pose, goal)
      measured[f"{moment}_fit_reliable"] = fit.reliable
    success = measured["end_overlap"] >= OVERLAP_SUCCESS
  return {"stopped": stopped, **measured, "success": success and not stopped}


def append_result(path: Path, row: dict[str, Any]) -> None:
  new = not path.is_file()
  with path.open("a", newline="") as handle:
    writer = csv.DictWriter(handle, list(row))
    if new:
      writer.writeheader()
    writer.writerow(row)


def collect(task: tyro.conf.Positional[Path], goal: int, steps: int = 0) -> None:
  cfg = load_task(task)
  if steps:
    cfg = dataclasses.replace(cfg, steps=steps)
  arm = TrossenArm(cfg.rig.arm_ip, ramp_s=cfg.control.ramp_s)
  goal_pose = cfg.goals[goal - 1] if cfg.goals else measure_goal(arm, cfg, goal)

  for run in range(1, cfg.runs + 1):
    for name, run_id in cfg.policies.items():
      folder = cfg.folder / f"goal{goal}" / name / f"run{run}"
      if folder.exists():
        continue
      policy = load_policy(cfg.onnx_file(name), goal_pose, cfg.control)
      while True:
        print(f"\ngoal {goal}, run {run} of {cfg.runs}, {name}")
        input(f"Place the object at start {run}, then Enter.")
        started = time.strftime("%Y-%m-%dT%H:%M:%S")
        trace, images = run_episode(arm, policy, cfg)
        if not trace:
          continue
        report(trace, policy)
        result = score(cfg, trace, images, goal_pose)
        print(result)
        if input("[a]ccept or [r]etry? ").strip().lower() == "a":
          break

      folder.mkdir(parents=True)
      for moment, views in images.items():
        for view, image in views.items():
          write_image(folder / f"{moment}_{view}.png", image)
      np.savez_compressed(folder / "trace.npz", **trace)
      episode = {
        "policy": name,
        "wandb_run": run_id,
        "goal": goal_pose,
        "started": started,
        "config": dataclasses.asdict(cfg),
        "result": result,
      }
      (folder / "episode.json").write_text(json.dumps(episode, indent=2) + "\n")
      row = {"encoder": name, "goal": goal, "run": run, **result}
      append_result(cfg.folder / "results.csv", row)
  print("Goal block complete; the arm holds at home.")
  arm.close()


if __name__ == "__main__":
  tyro.cli(collect)
