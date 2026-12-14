from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import OUT, REAL_RESULTS
from vbrl.analysis.dataset import FRAME_EVERY
from vbrl.analysis.feature_analysis import _write
from vbrl.analysis.pairs import _measure

TASKS = ("lift_cube", "push_t", "push_chain")
# The silhouette fit is single-threaded, ~5-9 s a frame for the chain.
FIT_WORKERS = 12
# The robot's own holding flag (gripper commanded closed, fingers > 4 mm apart) also
# fires on an empty gripper still closing. Held: the fingers stopped short of the
# sent position (the cube is 19 mm wide), still, for 0.5 s.
BLOCKED_MM = 8.0
STILL_M_S = 0.01
HELD_STEPS = 10
POSE = {
  "push_t": ("x", "y", "yaw"),
  "push_chain": ("x", "y", "yaw", "hinge_1", "hinge_2"),
}


def path(task: str) -> Path:
  return OUT / f"real_frames_{task}.csv.gz"


def fits(task: str) -> list[dict]:
  # The rig fit on every FRAME_EVERY-th external frame of every trial, and its
  # overlap with the trial's goal.
  from concurrent.futures import ProcessPoolExecutor
  from multiprocessing import get_context

  from vbrl.rig.measure import overlap

  root = REAL_RESULTS / task
  rows = []
  with ProcessPoolExecutor(FIT_WORKERS, mp_context=get_context("spawn")) as pool:
    for run in sorted(root.glob("goal*/*/run*")):
      trial = str(run.relative_to(root))
      goal = json.loads((run.parent.parent / "goal.json").read_text())["goal"]
      frames = np.load(run / "trace.npz")["external_frames"]
      steps = np.arange(0, len(frames), FRAME_EVERY)
      for step, fit in zip(
        steps, pool.map(_measure, frames[steps], [task] * len(steps)), strict=True
      ):
        rows.append(
          {
            "trial": trial,
            "step": int(step),
            **dict(zip(POSE[task], fit.pose, strict=False)),
            "fit_iou": fit.iou,
            "reliable": fit.reliable,
            "overlap": overlap(task, fit.pose, goal) if fit.reliable else "",
          }
        )
      print(f"{task} {trial}", flush=True)
  return rows


def held(trace: Any) -> Any:
  gap = 1000 * (trace["joint_pos"][:, -1] - trace["sent"][:, -1])
  blocked = (gap > BLOCKED_MM) & (np.abs(trace["joint_vel"][:, -1]) < STILL_M_S)
  run = np.zeros(len(blocked), dtype=int)
  for k, value in enumerate(blocked):
    run[k] = run[k - 1] + 1 if value and k else int(value)
  out = np.zeros(len(blocked), dtype=bool)
  for end in np.flatnonzero(run >= HELD_STEPS):
    out[end - HELD_STEPS + 1 : end + 1] = True
  return out


def lift_frames() -> list[dict]:
  # The cube is measured on the start image (as control.configurations): its
  # distance to the gripper center, held and the gripper's distance to the goal on
  # every FRAME_EVERY-th step and the last.
  from vbrl.analysis.behavior import read_csv
  from vbrl.analysis.control import _lift_start
  from vbrl.analysis.pairs import (
    _cube_rest_height,
    _exposure_ms,
    frame_joints,
    gripper_centres,
    sim_joints,
  )
  from vbrl.analysis.plot_style import RESULTS

  offsets = {}
  for r in read_csv(RESULTS / "features" / "pairs_lift_cube.csv"):
    offsets.setdefault(
      r["trial"], (float(r["cube_fit_dx_mm"]) / 1000, float(r["cube_fit_dy_mm"]) / 1000)
    )
  root = REAL_RESULTS / "lift_cube"
  rows = []
  for run in sorted(root.glob("goal*/*/run*")):
    trial = str(run.relative_to(root))
    episode = json.loads((run / "episode.json").read_text())
    trace = np.load(run / "trace.npz")
    cube, reliable = _lift_start(run, trial, offsets)
    joints = sim_joints(frame_joints(trace, _exposure_ms(episode, episode["camera"])))
    steps = np.append(np.arange(0, len(joints), FRAME_EVERY), len(joints) - 1)
    holding = held(trace)
    gripper = gripper_centres(joints[steps])[0]
    centre = np.array([cube[0], cube[1], _cube_rest_height()])
    for k, step in enumerate(steps):
      rows.append(
        {
          "trial": trial,
          "step": int(step),
          "gripper_cube_m": float(np.linalg.norm(gripper[k] - centre)),
          "holding": bool(holding[step]),
          "goal_distance_m": float(trace["goal_distance"][step]),
          "start_fit_reliable": reliable,
        }
      )
  return rows


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Object fit on every real frame.")
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    if args.force or not path(task).is_file():
      print(_write(path(task), lift_frames() if task == "lift_cube" else fits(task)))


if __name__ == "__main__":
  main()


__all__ = ["POSE", "fits", "held", "path"]
