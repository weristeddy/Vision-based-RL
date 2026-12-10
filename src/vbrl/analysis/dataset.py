from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date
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
  rollout_states,
)
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS, VARIANTS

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
BATCH = 256
SPLIT_SEED = 0
# Episode ids stay unique across the students' rollouts.
EPISODE_STRIDE = 1_000_000
REACH_M = 0.03
MIN_PAIR_IOU = {"push_t": 0.8, "lift_cube": 0.8, "push_chain": 0.8}
# (grid step in metres, half-width in steps): 2 mm over +-10 mm, then 1 mm over +-2 mm.
CUBE_FIT_STEPS = ((0.002, 5), (0.001, 2))
GRIPPER_WINDOW = 31
DARK_FRACTION = 0.5
RANGE_MARGIN_M = 0.01
# One sampling rule for both tasks, in simulation and on the robot: every 5th control
# step (0.25 s at 20 Hz); Lift-Cube until the gripper center is within 3 cm of the
# cube. Lift-Cube's approach lasts only ~1-1.3 s.
FRAME_EVERY = 5
PROBE_STATES = 5000
# Candidates rolled out per state kept, so the kept states spread over many episodes.
CANDIDATE_FACTOR = 4
FIT_WORKERS = 12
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
    k: torch.tensor(v, device=env.device) for k, v in _geoms(env, task).items()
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
    return {"chain_world": objects[:, :5]}
  return {"object_world": objects[:, :3]}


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


def _dark_near(image: Any, twin: Any) -> Any:
  import cv2

  # The arm is black on a light table: dark pixels in a window around the twin's
  # gripper, darker than half the window's median brightness.
  window = cv2.dilate(twin.astype(np.uint8), np.ones((GRIPPER_WINDOW,) * 2, np.uint8))
  gray = image.astype(np.float32).mean(-1)
  inside = window > 0
  return inside & (gray < DARK_FRACTION * np.median(gray[inside]))


def gripper_iou(image: Any, twin: Any) -> float:
  if twin.sum() < MIN_PIXELS:
    return float("nan")
  return _iou(_dark_near(image, twin), twin)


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


def real_pool(task: str, every: int) -> tuple[Any, States, list[dict]]:
  from concurrent.futures import ProcessPoolExecutor
  from multiprocessing import get_context

  images, states, rows = [], [], []
  root = Path("artifacts/real_eval", task)
  # The silhouette fit is single-threaded, ~5-9 s a frame for the chain.
  pool = ProcessPoolExecutor(FIT_WORKERS, mp_context=get_context("spawn"))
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
      frames, run_states, keep = real_frames(run, every, pool)
      steps = np.arange(0, len(keep) * every, every)[: len(keep)]
      rows += [
        {"trial": trial, "step": int(s), "fit": "reliable" if ok else "unreliable"}
        for s, ok in zip(steps, keep, strict=True)
      ]
    images.append(frames)
    states.append(run_states)
    print(f"{trial}: {int(np.sum(keep))} of {len(keep)} fits reliable", flush=True)
  pool.shutdown()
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


def real_starts(task: str) -> Any:
  import csv
  import json

  if task != "lift_cube":
    path = Path("artifacts/real_eval", task, "results.csv")
    with path.open() as handle:
      rows = [r for r in csv.DictReader(handle) if r["start_fit_reliable"] == "True"]
    return np.array([json.loads(r["start_pose"]) for r in rows])
  # The cube is still at its start in every Lift-Cube pair (cut before 3 cm).
  return np.load(folder(task) / "real.npz")["objects"][:, :2]


def real_goals(task: str) -> Any:
  return np.unique(np.load(folder(task) / "real.npz")["goals"], axis=0)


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


def build(
  task: str,
  students: dict[str, str],
  count: int,
  every: int,
  force: bool,
  redo_rollouts: bool = False,
) -> Path:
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
    fitted = np.array([r["fit"] in ("reliable", "start") for r in rows])
    twins = render_set(task, REFERENCE, real.take(np.flatnonzero(fitted)), rig=True)
    k = 0
    for i, row in enumerate(rows):
      row["object_iou"] = row["goal_iou"] = ""
      if not fitted[i]:
        row["kept"], row["reason"] = False, f"object fit {row['fit']}"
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
    keep = np.array([r["kept"] for r in rows if r["fit"] in ("reliable", "start")])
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
  # Spawn the rollouts' objects over the real trials' start positions: the real
  # Lift-Cube cubes lay far outside the students' training range (x 0.30-0.35,
  # y +-0.10); every position the T reached in the pairs stretched the box to its
  # outliers (57 % of the held-out states outside the workspace).
  # The push tasks also start like the real trials: shape and yaw around the
  # real starts', goals the real goals (pairs.START_MARGIN_RAD).
  starts = real_starts(task)
  object_xy = list(
    zip(
      starts[:, :2].min(0) - RANGE_MARGIN_M,
      starts[:, :2].max(0) + RANGE_MARGIN_M,
      strict=True,
    )
  )
  like_real = (
    {"starts": starts, "goals": real_goals(task)} if task != "lift_cube" else {}
  )
  states_file, path = out / "states.npz", out / "train.npz"
  if force or redo_rollouts or not states_file.is_file() or not path.is_file():
    # Candidates by the sampling rule, many episodes; the object out of view is
    # dropped as for the real frames; then each student's share at random. The
    # images share the twins' rig geometry with the training distribution's look.
    share = count // len(students)
    parts, extras, images = [], [], []
    for k, (variant, run) in enumerate(students.items()):
      part, extra = rollout_states(
        task_id(task, variant),
        run,
        share * CANDIDATE_FACTOR,
        every,
        REACH_M,
        object_xy=object_xy,
        episode_s=real_trial_seconds(task),
        **like_real,
      )
      if part.objects.shape[1] == 7:
        part = States(part.joints, on_rig_table(part.objects), part.goals)
      rendered = render_set(task, TRAINING, part, keep_masks=True, rig=True)
      pixels = rendered["object_masks"].reshape(len(part), -1).sum(1)
      visible = np.flatnonzero(pixels >= MIN_PIXELS)
      if len(visible) < share:
        raise RuntimeError(f"{variant}: {len(visible)} in view, {share} needed.")
      pick = np.sort(
        np.random.default_rng(SPLIT_SEED + k).choice(visible, share, False)
      )
      extra = {key: value[pick] for key, value in extra.items()}
      extra["episode"] = extra["episode"] + k * EPISODE_STRIDE
      extra["variant"] = np.full(share, variant)
      extra["candidates"] = np.full(share, len(part))
      extra["candidates_in_view"] = np.full(share, len(visible))
      parts.append(part.take(pick))
      extras.append(extra)
      images.append({key: value[pick] for key, value in rendered.items()})
    states = States(
      *(
        np.concatenate([getattr(p, f) for p in parts])
        for f in ("joints", "objects", "goals")
      )
    )
    extra = {key: np.concatenate([e[key] for e in extras]) for key in extras[0]}
    check = gripper_centres(states.joints)[0] - extra["ee_site"]
    np.savez_compressed(
      states_file,
      joints=states.joints,
      objects=states.objects,
      goals=states.goals,
      kinematics_error_m=np.linalg.norm(check, axis=1),
      **extra,
    )
    np.savez_compressed(
      path,
      index=np.arange(len(states)),
      geometry="rig",
      **{
        key: np.concatenate([i[key] for i in images])
        for key in images[0]
        if key.startswith("obs_")
      },
    )
  manifest(task, students, every)
  return out


def manifest(task: str, students: dict, every: int) -> Path:
  from vbrl.analysis.behavior import deployed

  out = folder(task)
  data = np.load(out / "states.npz")
  real = np.load(out / "real.npz")
  path = ANALYSIS / task / "manifest.json"
  path.write_text(
    json.dumps(
      {
        "task": task,
        "states": int(len(data["joints"])),
        "states_per_student": {v: int((data["variant"] == v).sum()) for v in students},
        "episodes": int(len(np.unique(data["episode"]))),
        "probe_fit": "all rollout states; tested only on the pairs",
        "rollout": {
          "students": students,
          "config": "play, training distribution",
          "scene": TRAINING,
          "every_nth_step": every,
          "seed": 0,
        },
        "render_scene": {"probe_states": TRAINING, "twins": REFERENCE},
        "real": {
          "source": f"artifacts/real_eval/{task}/goal*/*/run*/trace.npz",
          "every_nth_frame": every,
          "pairs": int(len(real["trial"])),
          "trials": int(len(np.unique(real["trial"]))),
          "min_pair_iou": MIN_PAIR_IOU[task],
          "reach_cut_m": REACH_M if task == "lift_cube" else None,
          "cube_fit": "per trial on the wrist frames, from the external fit"
          if task == "lift_cube"
          else None,
        },
        "kinematics_check_max_error_mm": float(1000 * data["kinematics_error_m"].max()),
        "deployed_seeds": deployed(task),
        "commit": _commit(),
        "date": date.today().isoformat(),
      },
      indent=2,
    )
    + "\n"
  )
  return path


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import deployed

  parser = argparse.ArgumentParser(description="Feature analysis images of a task.")
  parser.add_argument(
    "--task", required=True, choices=("lift_cube", "push_t", "push_chain")
  )
  parser.add_argument("--states", type=int, default=PROBE_STATES, help="in total")
  parser.add_argument("--every", type=int, default=FRAME_EVERY)
  parser.add_argument("--force", action="store_true")
  parser.add_argument(
    "--redo-rollouts", action="store_true", help="keep the real pairs"
  )
  args = parser.parse_args(argv)
  # The main variants' students; appendix variants are measured on the same data.
  students = {
    v: run for v, run in deployed(args.task).items() if not VARIANTS[v].appendix
  }
  print(
    build(
      args.task,
      students,
      args.states,
      args.every,
      args.force,
      args.redo_rollouts,
    )
  )


if __name__ == "__main__":
  main()


__all__ = [
  "REFERENCE",
  "RENDER_VARIANT",
  "TRAINING",
  "build",
  "folder",
  "probe_states",
  "real_goals",
  "real_starts",
  "probe_targets",
  "render_set",
  "task_id",
]
