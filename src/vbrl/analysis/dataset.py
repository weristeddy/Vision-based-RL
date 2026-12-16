from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.pairs import (
  OBJECT,
  States,
  cube_in_gripper,
  gripper_centres,
  make_env,
  on_rig_table,
  real_frames,
  real_lift_frames,
  render,
  within_home,
)
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS

TRAINING = "real_texture_wood"
REFERENCE = "wood049"
# Any visual variant: they share scene and camera, the renders do not depend on it.
RENDER_VARIANT = "DinoV2ViTS14-AfaFull6"
GRIPPER = (
  "robot/link_6",
  "robot/carriage_",
  "robot/gripper_",
  "robot/camera_mount_d405",
  "robot/camera_link",
)
GOAL = ("goal_marker",)
MASKS = ("masks", "object_masks", "goal_masks", "robot_masks")
BATCH = 256
REACH_M = 0.03
MIN_PAIR_IOU = {"push_t": 0.8, "lift_cube": 0.8, "push_chain": 0.8}
# (grid step in metres, half-width in steps): 2 mm over +-10 mm, then 1 mm over +-2 mm.
CUBE_FIT_STEPS = ((0.002, 5), (0.001, 2))
# One sampling rule for both tasks, in simulation and on the robot: every 5th control
# step (0.25 s at 20 Hz); Lift-Cube until the gripper center is within 3 cm of the
# cube. Lift-Cube's approach lasts only ~1-1.3 s.
FRAME_EVERY = 5
# Fewer mask pixels than this on both sides: the object is out of view.
MIN_PIXELS = 20


def task_id(task: str, variant: str) -> str:
  # Chain Pushing's students see the goal only as the outline in the image.
  scene = "WoodTableImageGoal" if task == "push_chain" else "WoodTable"
  return f"Mjlab-{TASKS[task].wandb}-{scene}-{variant}-Trossen"


def folder(task: str) -> Path:
  return ANALYSIS / task / "dataset"


def _geoms(env: Any, task: str) -> dict[str, Any]:
  model = env.sim.mj_model
  names = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
  obj = (f"{OBJECT[task]}/",)
  return {
    "masks": np.array([n.startswith((*GRIPPER, *GOAL, *obj)) for n in names]),
    "object_masks": np.array([n.startswith(obj) for n in names]),
    "goal_masks": np.array([n.startswith(GOAL) for n in names]),
    "robot_masks": np.array([n.startswith("robot/") for n in names]),
  }


def render_set(
  task: str,
  scene: str,
  states: States,
  keep_masks: bool = True,
  rig: bool = False,
  tilt: bool | None = None,
  fixed_appearance: bool = False,
  masks: tuple[str, ...] = MASKS,
) -> dict[str, Any]:
  import mujoco
  import torch

  size = min(BATCH, len(states))
  env = make_env(
    task_id(task, RENDER_VARIANT),
    scene,
    size,
    segmentation=True,
    rig=rig,
    fixed_appearance=fixed_appearance,
  )
  selected = {
    k: torch.tensor(v, device=env.device)
    for k, v in _geoms(env, task).items()
    if k in masks
  }
  parts: dict[str, list] = {}
  for start in range(0, len(states), size):
    index = np.arange(start, min(start + size, len(states)))
    # A reset redraws the scene's appearance before every batch.
    env.reset()
    out = render(env, task, states.take(index), rig=rig if tilt is None else tilt)
    count = len(index)
    ids, kinds = out["segmentation"][:count].unbind(-1)
    geom = kinds == int(mujoco.mjtObj.mjOBJ_GEOM)
    if keep_masks:
      for name, chosen in selected.items():
        mask = geom & chosen[ids.clamp(min=0)]
        parts.setdefault(name, []).append(mask.cpu().numpy())
    for group, value in out["obs"].items():
      parts.setdefault(f"obs_{group}", []).append(value[:count].cpu().numpy())
  env.close()
  return {key: np.concatenate(value) for key, value in parts.items()}


def probe_states(task: str, which: str) -> States:
  # The states as rendered: rollout cubes lifted onto the calibrated table plane.
  data = np.load(folder(task) / ("states.npz" if which == "train" else "real.npz"))
  objects = data["objects"]
  if which == "train" and objects.shape[1] == 7:
    objects = on_rig_table(objects)
  return States(data["joints"], objects, data["goals"])


def probe_targets(task: str, states: States) -> dict[str, Any]:
  objects = np.asarray(states.objects)
  if task == "lift_cube":
    cubes = objects[:, :3].copy()
    if objects.shape[1] == 3:
      from vbrl.analysis.pairs import _cube_rest_height, table_height

      cubes[:, 2] = _cube_rest_height() + table_height(cubes[:, :2])
    return {
      "cube_gripper": cube_in_gripper(states.joints, cubes),
      "cube_world": objects[:, :2],
    }
  if task == "push_chain":
    from vbrl.analysis.probes import canonical

    goals = np.asarray(states.goals)
    return {
      "chain_world": canonical(objects[:, :5]),
      "goal_world": canonical(goals[:, :5]),
    }
  return {"object_world": objects[:, :3]}


def in_view(task: str, which: str, target: str) -> Any:
  # Which probe states ("train") or pairs ("real") show the target's part: all of
  # them for the object, at least MIN_PIXELS of the mask for IN_VIEW targets. The
  # pairs read the twin's mask; the probe states are rendered once for their masks,
  # as probe_data selected them for the object.
  from vbrl.analysis.probes import IN_VIEW

  states = probe_states(task, which)
  if target not in IN_VIEW:
    return np.ones(len(states), dtype=bool)
  kind = IN_VIEW[target]
  if which == "real":
    masks = np.load(folder(task) / "real_sim.npz")[kind]
    return masks.reshape(len(masks), -1).sum(1) >= MIN_PIXELS
  path = folder(task) / f"pixels_{kind}.npz"
  if not path.is_file() or len(np.load(path)["pixels"]) != len(states):
    pixels = []
    for start in range(0, len(states), BATCH * 32):
      part = states.take(np.arange(start, min(start + BATCH * 32, len(states))))
      masks = render_set(task, TRAINING, part, masks=(kind,), rig=True)[kind]
      pixels.append(masks.reshape(len(masks), -1).sum(1))
    np.savez_compressed(path, pixels=np.concatenate(pixels))
  return np.load(path)["pixels"] >= MIN_PIXELS


def _iou(a: Any, b: Any) -> float:
  a, b = a.astype(bool), b.astype(bool)
  if a.sum() < MIN_PIXELS and b.sum() < MIN_PIXELS:
    return float("nan")
  return float((a & b).sum() / max((a | b).sum(), 1))


def _wrist_red(image: Any) -> Any:
  from vbrl.rig.measure import (
    CHROMATICITY_MARGIN,
    MIN_INTENSITY,
    _largest_region,
  )

  rgb = image.astype(np.float32)
  intensity = rgb.sum(-1)
  green = rgb[..., 1] / np.maximum(intensity, 1.0)
  valid = intensity > MIN_INTENSITY
  green -= np.median(green[valid])
  return _largest_region(((green < -CHROMATICITY_MARGIN) & valid).astype(np.uint8))


def _tape(view: Any, image: Any) -> Any:
  from vbrl.rig.measure import (
    CHROMATICITY_MARGIN,
    MIN_INTENSITY,
    WORKSPACE,
    _fill,
    _placed,
    _rectangle,
  )

  # rig.measure.colour_masks' rule for the tape, without filling the outline.
  rgb = image.astype(np.float32)
  intensity = rgb.sum(axis=-1)
  workspace = np.zeros((view.height, view.width), np.uint8)
  _fill(workspace, view.project(_placed(view, _rectangle(*WORKSPACE), (0, 0, 0), 0.0)))
  green = rgb[..., 1] / np.maximum(intensity, 1.0)
  valid = (workspace > 0) & (intensity > MIN_INTENSITY)
  green -= np.median(green[valid])
  return (green > CHROMATICITY_MARGIN) & valid


def pair_ious(task: str, image: Any, twin: dict, k: int) -> tuple[float, float]:
  from vbrl.rig.measure import colour_masks, view_for

  if task == "lift_cube":
    return _iou(_wrist_red(image), twin["object_masks"][k]), float("nan")
  view = view_for(image)
  red, _ = colour_masks(view, image)
  return _iou(red, twin["object_masks"][k]), _iou(
    _tape(view, image), twin["goal_masks"][k]
  )


def cached_fits(task: str) -> dict[str, list]:
  # The rig fit of every FRAME_EVERY-th frame, from analysis.real_fits.
  from types import SimpleNamespace

  from vbrl.analysis.feature_analysis import _read
  from vbrl.analysis.real_fits import POSE, path

  out: dict[str, list] = {}
  for r in sorted(_read(path(task)), key=lambda r: (r["trial"], int(r["step"]))):
    pose = tuple(float(r[c]) for c in POSE[task])
    out.setdefault(r["trial"], []).append(
      SimpleNamespace(pose=pose, reliable=r["reliable"] == "True")
    )
  return out


def real_pool(task: str, every: int) -> tuple[Any, States, list[dict]]:
  images, states, rows = [], [], []
  root = Path("artifacts/real_eval", task)
  fitted = cached_fits(task) if task != "lift_cube" else {}
  # The silhouette fit is single-threaded, ~5-9 s a frame for the chain.
  for run in sorted(root.glob("goal*/*/run*")):
    trial = str(run.relative_to(root))
    if task == "lift_cube":
      frames, run_states, steps, info = real_lift_frames(run, every, REACH_M)
      keep = np.full(len(steps), info["start_fit_reliable"])
      reason = "" if info["start_fit_reliable"] else "start fit unreliable"
      rows += [
        {
          "trial": trial,
          "step": int(s),
          "trial_steps": info["steps"],
          "cut_step": info["cut_step"],
          "fit": "start" if keep[i] else reason,
        }
        for i, s in enumerate(steps)
      ]
    else:
      frames, run_states, keep = real_frames(run, every, fits=fitted[trial])
      steps = np.arange(0, len(keep) * every, every)[: len(keep)]
      rows += [
        {"trial": trial, "step": int(s), "fit": "reliable" if ok else "unreliable"}
        for s, ok in zip(steps, keep, strict=True)
      ]
    images.append(frames)
    states.append(run_states)
    print(f"{trial}: {int(np.sum(keep))} of {len(keep)} fits reliable", flush=True)
  joined = States(
    *(
      np.concatenate([getattr(s, f) for s in states])
      for f in ("joints", "objects", "goals")
    )
  )
  return np.concatenate(images), joined, rows


def _render_ious(env: Any, task: str, states: States, reds: list) -> Any:
  import mujoco
  import torch

  chosen = torch.tensor(_geoms(env, task)["object_masks"], device=env.device)
  out = []
  for start in range(0, len(states), BATCH):
    index = np.arange(start, min(start + BATCH, len(states)))
    segmentation = render(env, task, states.take(index), rig=True)["segmentation"]
    ids, kinds = segmentation[: len(index)].unbind(-1)
    masks = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & chosen[ids.clamp(min=0)]
    masks = masks.cpu().numpy()
    out += [_iou(reds[k], m) for k, m in zip(index, masks, strict=True)]
  return np.array(out)


def fit_cubes_in_wrist(images: Any, states: States, rows: list[dict]) -> Any:
  # Push-T fits the T on the policy's own camera; the cube comes from the external
  # camera, whose calibration differs from the arm and wrist camera's by ~6 mm.
  # Fit the cube's x, y per trial on its wrist frames (the cube cannot move before
  # the 3 cm cut), starting from the external fit, as the rig fit does for the T.
  task = "lift_cube"
  env = make_env(
    task_id(task, RENDER_VARIANT), REFERENCE, BATCH, segmentation=True, rig=True
  )
  reds = [_wrist_red(image) for image in images]
  trials = np.array([r["trial"] for r in rows])
  offsets = np.zeros((len(rows), 2))
  for trial in dict.fromkeys(trials):
    frames = [
      k
      for k in np.flatnonzero(trials == trial)
      if rows[k]["fit"] == "start" and reds[k].sum() >= MIN_PIXELS
    ]
    if not frames:
      continue
    best = np.zeros(2)
    for step, reach in CUBE_FIT_STEPS:
      grid = [
        best + step * np.array((i, j))
        for i in range(-reach, reach + 1)
        for j in range(-reach, reach + 1)
      ]
      shifted = []
      for offset in grid:
        for k in frames:
          objects = states.objects[k : k + 1].copy()
          objects[0, :2] += offset
          shifted.append(
            States(states.joints[k : k + 1], objects, states.goals[k : k + 1])
          )
      batch = States(
        *(
          np.concatenate([getattr(x, f) for x in shifted])
          for f in ("joints", "objects", "goals")
        )
      )
      ious = _render_ious(env, task, batch, [reds[k] for _ in grid for k in frames])
      score = np.nan_to_num(ious.reshape(len(grid), len(frames)), nan=0.0).mean(1)
      best = grid[int(np.argmax(score))]
    offsets[trials == trial] = best
  env.close()
  return offsets


def real_trial_seconds(task: str) -> float:
  # The robot ran Push-T for 20 s, twice the 10 s training episode: the session's
  # steps at the simulator's control period (the export's control_hz).
  from mjlab.tasks.registry import load_env_cfg

  from vbrl.deployment.session import load_session

  steps = load_session(Path("configs/deployment") / f"{task}.yaml").steps
  cfg = load_env_cfg(task_id(task, RENDER_VARIANT), play=True)
  return steps * cfg.decimation * cfg.sim.mujoco.timestep


def overlay_sheet(task: str, real: Any, twin: Any, count: int = 12) -> Path:
  from PIL import Image

  pick = np.sort(
    np.random.default_rng(0).choice(len(real), min(count, len(real)), False)
  )
  rows = [
    np.concatenate(
      [
        real[k],
        twin[k].transpose(1, 2, 0),
        (real[k] // 2 + twin[k].transpose(1, 2, 0) // 2),
      ],
      1,
    )
    for k in pick
  ]
  path = RESULTS / "features" / f"pair_overlays_{task}.png"
  path.parent.mkdir(parents=True, exist_ok=True)
  half = len(rows) // 2 or 1
  grid = [np.concatenate(rows[i : i + half], 0) for i in range(0, len(rows), half)]
  Image.fromarray(np.concatenate(grid, 1)).save(path)
  return path


def _commit() -> str:
  out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True)
  return out.stdout.decode().strip()


def build(task: str, every: int, force: bool) -> Path:
  import csv

  out = folder(task)
  out.mkdir(parents=True, exist_ok=True)
  if force or not (out / "real.npz").is_file():
    images, real, rows = real_pool(task, every)
    if task == "lift_cube":
      offsets = fit_cubes_in_wrist(images, real, rows)
      real.objects[:, :2] += offsets
      for row, (dx, dy) in zip(rows, offsets, strict=True):
        row["cube_fit_dx_mm"], row["cube_fit_dy_mm"] = 1000 * dx, 1000 * dy
    near = within_home(real.objects, gripper_centres(real.joints)[0])
    for row, ok in zip(rows, near, strict=True):
      row["within_home"] = bool(ok)
    fitted = np.array([r["fit"] in ("reliable", "start") for r in rows]) & near
    twins = render_set(task, REFERENCE, real.take(np.flatnonzero(fitted)), rig=True)
    k = 0
    for i, row in enumerate(rows):
      row["object_iou"] = row["goal_iou"] = ""
      if row["fit"] not in ("reliable", "start"):
        row["kept"], row["reason"] = False, f"object fit {row['fit']}"
        continue
      if not row["within_home"]:
        row["kept"], row["reason"] = False, "arm beyond home distance"
        continue
      obj, goal = pair_ious(task, images[i], twins, k)
      row["object_iou"], row["goal_iou"] = obj, goal
      # The goal is reported, not checked: a 1 px offset halves a thin outline's
      # IoU. The arm needs no check: exact joints, calibrated camera.
      if np.isnan(obj) or twins["object_masks"][k].sum() < MIN_PIXELS:
        row["kept"], row["reason"] = False, "object out of view"
      else:
        row["kept"] = obj >= MIN_PAIR_IOU[task]
        row["reason"] = "" if row["kept"] else f"object IoU < {MIN_PAIR_IOU[task]}"
      k += 1
    keep = np.array([r["kept"] for r, f in zip(rows, fitted, strict=True) if f])
    chosen = np.flatnonzero(fitted)[keep]
    twin = {key: value[keep] for key, value in twins.items()}
    pair = real.take(chosen)
    meta = {
      "trial": np.array([rows[i]["trial"] for i in chosen]),
      "step": np.array([rows[i]["step"] for i in chosen]),
      "joints": pair.joints,
      "objects": pair.objects,
      "goals": pair.goals,
    }
    np.savez_compressed(out / "real_sim.npz", **twin, **meta)
    real_obs = {**twin, "obs_camera": images[chosen].transpose(0, 3, 1, 2)}
    np.savez_compressed(out / "real.npz", **real_obs, **meta)
    overlay_sheet(task, images[chosen], twin["obs_camera"])
    report = RESULTS / "features" / f"pairs_{task}.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", newline="") as handle:
      writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(rows[0])))
      writer.writeheader()
      writer.writerows(rows)
  return out


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Real frames and their twins.")
  parser.add_argument("--task", required=True, choices=TASKS)
  parser.add_argument("--every", type=int, default=FRAME_EVERY)
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  print(build(args.task, args.every, args.force))


if __name__ == "__main__":
  main()


__all__ = [
  "REFERENCE",
  "RENDER_VARIANT",
  "TRAINING",
  "build",
  "folder",
  "in_view",
  "probe_states",
  "probe_targets",
  "render_set",
  "task_id",
]
