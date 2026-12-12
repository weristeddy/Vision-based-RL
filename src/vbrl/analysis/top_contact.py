from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from vbrl.analysis.behavior import OUT, REAL_RESULTS
from vbrl.analysis.dataset import RENDER_VARIANT, folder, task_id
from vbrl.analysis.feature_analysis import _read, _write
from vbrl.analysis.real_fits import POSE
from vbrl.analysis.real_fits import path as fits_path

TASKS = ("push_t", "push_chain")
PADS = ("robot/gripper_left_pad", "robot/gripper_right_pad")
# A pad corner over a part and less than this above its top face touches it.
TOP_MARGIN_M = 0.002
# A pad within this of the object, and not over it, is pushing from the side.
NEAR_M = 0.03
# Frames whose fit is unreliable (often the arm covers the object) take the last
# reliable pose of the trial, at most this many control steps old.
CARRY_STEPS = 20
CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


class Fingertips:
  # The corners of both finger pads for any joint vector, from the arm model.
  def __init__(self, task: str) -> None:
    import mujoco

    from vbrl.analysis.pairs import make_env

    env = make_env(task_id(task, RENDER_VARIANT), "wood049", 1)
    self.model = env.sim.mj_model
    env.close()
    self.data = mujoco.MjData(self.model)
    names = [self.model.joint(i).name for i in range(self.model.njnt)]
    self.qpos = np.array(
      [self.model.jnt_qposadr[i] for i, n in enumerate(names) if n.startswith("robot/")]
    )
    self.pads = [self.model.geom(name).id for name in PADS]

  def __call__(self, joints: Any) -> Any:
    import mujoco

    out = np.empty((len(joints), len(self.pads) * len(CORNERS), 3))
    for n, q in enumerate(np.asarray(joints, dtype=float)):
      self.data.qpos[self.qpos] = q
      mujoco.mj_kinematics(self.model, self.data)
      corners = [
        self.data.geom_xpos[g]
        + (CORNERS * self.model.geom_size[g]) @ self.data.geom_xmat[g].reshape(3, 3).T
        for g in self.pads
      ]
      out[n] = np.concatenate(corners)
    return out


def measure(task: str, objects: Any, points: Any, tilted: bool) -> dict[str, Any]:
  # Per frame: a pad corner over a part's footprint and below its top (+ margin);
  # over the footprint at any height; the lowest pad corner's height above the
  # table; a pad corner within NEAR_M of the footprint.
  from vbrl.analysis.pairs import table_height
  from vbrl.rig.measure import bodies, object_xml, parts

  n = len(points)
  table = (
    table_height(points.reshape(-1, 3)[:, :2]).reshape(n, -1)
    if tilted
    else np.zeros(points.shape[:2])
  )
  height = points[..., 2] - table
  touch = np.zeros(n, bool)
  over = np.zeros(n, bool)
  gap = np.full(points.shape[:2], np.inf)
  poses = np.array([bodies(task, pose) for pose in objects])
  for link, kind, centre, extent, _, high in parts(object_xml(task)):
    x, y, yaw = (poses[:, link, i][:, None] for i in range(3))
    dx, dy = points[..., 0] - x, points[..., 1] - y
    u = np.cos(yaw) * dx + np.sin(yaw) * dy - centre[0]
    v = -np.sin(yaw) * dx + np.cos(yaw) * dy - centre[1]
    if kind == "box":
      outside = np.hypot(
        np.maximum(np.abs(u) - extent[0], 0), np.maximum(np.abs(v) - extent[1], 0)
      )
    else:
      outside = np.maximum(np.hypot(u, v) - extent[0], 0)
    inside = outside == 0
    over |= inside.any(1)
    touch |= (inside & (height < high + TOP_MARGIN_M)).any(1)
    gap = np.minimum(gap, outside)
  near = (gap < NEAR_M).any(1) & ~over
  return {
    "top_contact": touch,
    "over_object": over,
    "near_side": near,
    "lowest_pad_m": height.min(1),
  }


def real_frames(task: str, tips: Fingertips) -> list[dict]:
  from vbrl.analysis.pairs import _exposure_ms, frame_joints, sim_joints

  fits: dict[str, dict[int, dict]] = {}
  for r in _read(fits_path(task)):
    fits.setdefault(r["trial"], {})[int(r["step"])] = r
  rows = []
  for trial, frames in sorted(fits.items()):
    run = REAL_RESULTS / task / trial
    episode = json.loads((run / "episode.json").read_text())
    trace = np.load(run / "trace.npz")
    joints = sim_joints(frame_joints(trace, _exposure_ms(episode, "external")))
    steps, poses, last = [], [], None
    for step in sorted(frames):
      if frames[step]["reliable"] == "True":
        last = step
      if last is not None and step - last <= CARRY_STEPS:
        steps.append(step)
        poses.append([float(frames[last][c]) for c in POSE[task]])
    if not steps:
      continue
    found = measure(task, np.array(poses), tips(joints[steps]), tilted=True)
    for k, step in enumerate(steps):
      rows.append(
        {
          "source": "real",
          "variant": trial.split("/")[1],
          "trial": trial,
          "step": step,
          **{key: value[k] for key, value in found.items()},
        }
      )
  return rows


def sim_frames(task: str, tips: Fingertips) -> list[dict]:
  # The students' own rollouts in the training distribution (the probe data's
  # rollout half), on the flat simulated table.
  states = np.load(folder(task) / "states.npz")
  pick = np.flatnonzero(states["source"] == "rollout")
  found = measure(task, states["objects"][pick], tips(states["joints"][pick]), False)
  return [
    {
      "source": "sim",
      "variant": str(states["variant"][i]),
      "trial": int(states["episode"][i]),
      "step": int(states["step"][i]),
      **{key: value[k] for key, value in found.items()},
    }
    for k, i in enumerate(pick)
  ]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Fingertips on top of the object.")
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    tips = Fingertips(task)
    rows = real_frames(task, tips) + sim_frames(task, tips)
    print(_write(OUT / f"top_contact_{task}.csv.gz", rows))


if __name__ == "__main__":
  main()


__all__ = ["CARRY_STEPS", "Fingertips", "measure"]
