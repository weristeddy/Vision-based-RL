from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.plot_style import RESULTS

OUT = RESULTS / "measurement"
TASKS = ("lift_cube", "push_t", "push_chain")
SAMPLES = 512
SEED = 0
BATCH = 32
WORKERS = 12
POSITION_STD = 0.03
ANGLE_STD = math.radians(30.0)
SUCCESS = 0.90
SCENE = "real_table"
EXTERNAL_SERIAL = "260322270027"
WRIST_SERIAL = "412622271761"
# Stills of the trial outcomes and goals; the policy's 224 center crop of 424 x 240.
RESOLUTIONS = {"1280x720": (1280, 720, None), "224": (424, 240, 224)}
# Mean shift of the wrist refinement over the 90 real trials (pairs_lift_cube.csv):
# how far the external fit and the wrist camera disagree on the cube.
WRIST_DISAGREEMENT_M = (-0.0050, 0.0034)
# Rest heights of the object's origin: half its height.
AT_REST = {"push_t": 0.012, "push_chain": 0.015}
HOME_GOAL = {"lift_cube": (0.35, 0.0, 0.3)}


@dataclasses.dataclass(frozen=True)
class Lens:
  matrix: Any
  distortion: Any
  width: int
  height: int
  margin: int

  @classmethod
  def load(cls, serial: str, resolution: str) -> Lens:
    from vbrl.paths import checkout_root
    from vbrl.rig.view import INTRINSICS

    width, height, crop = RESOLUTIONS[resolution]
    cameras = json.loads((checkout_root() / INTRINSICS).read_text())
    mode = next(c for c in cameras if c["serial"] == serial)["modes"][
      f"{width}x{height}"
    ]
    native = mode["native"]
    matrix = np.array(
      [[native["fx"], 0.0, native["cx"]], [0.0, native["fy"], native["cy"]], [0, 0, 1]]
    )
    if crop:
      matrix[0, 2] -= (width - crop) // 2
      matrix[1, 2] -= (height - crop) // 2
      width = height = crop
    distortion = np.array(mode["distortion"]["coeffs"], dtype=float)
    lens = cls(matrix, distortion, width, height, 0)
    shift = np.abs(lens._undistorted() - lens._grid()).max()
    return dataclasses.replace(lens, margin=int(math.ceil(shift)) + 2)

  def _grid(self) -> Any:
    u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
    return np.stack([u, v], -1).reshape(-1, 2).astype(np.float64)

  def _undistorted(self) -> Any:
    import cv2

    points = self._grid().reshape(-1, 1, 2)
    out = cv2.undistortPoints(points, self.matrix, self.distortion, P=self.matrix)
    return out.reshape(-1, 2)

  @property
  def pinhole(self) -> tuple[Any, int, int]:
    matrix = self.matrix.copy()
    matrix[:2, 2] += self.margin
    return matrix, self.width + 2 * self.margin, self.height + 2 * self.margin

  def maps(self) -> tuple[Any, Any]:
    source = (self._undistorted() + self.margin).astype(np.float32)
    shape = (self.height, self.width)
    return source[:, 0].reshape(shape), source[:, 1].reshape(shape)


def _lens_camera(
  spec_fn: Any, camera: str, matrix: Any, width: int, height: int
) -> Any:
  # As pairs._real_camera: mujoco_warp reads the principal point from the center.
  # Its pixel k spans [k, k + 1], OpenCV's is centered on k: without the half pixel the
  # fits were 0.5 px off in u and v (-0.7 mm at 1280 x 720, -2.4 mm at 224).
  matrix = matrix.copy()
  matrix[:2, 2] += 0.5
  unit = 1e-3

  def build() -> Any:
    spec = spec_fn()
    cam = spec.camera(camera)
    cam.resolution = [width, height]
    cam.sensor_size = [width * unit, height * unit]
    cam.focal_length = [matrix[0, 0] * unit, matrix[1, 1] * unit]
    cam.principal_length = [
      (width / 2 - matrix[0, 2]) * unit,
      (height / 2 - matrix[1, 2]) * unit,
    ]
    return spec

  return build


class Renderer:
  # The twins' path (pairs.make_env, set_states with the calibrated table plane), the
  # camera at a fit resolution with the D405's distortion, the rig's single object
  # and marker colors, objects at rest, no shadows.
  def __init__(self, task: str, camera: str, lens: Lens, count: int) -> None:
    from vbrl.analysis.dataset import RENDER_VARIANT, task_id
    from vbrl.analysis.pairs import make_env

    matrix, width, height = lens.pinhole
    self.task, self.lens = task, lens
    self.maps = lens.maps()

    def modify(cfg: Any) -> None:
      sensor = next(s for s in cfg.scene.sensors if hasattr(s, "data_types"))
      new = dataclasses.replace(
        sensor,
        camera_name=f"robot/{camera}",
        width=width,
        height=height,
        use_shadows=False,
      )
      cfg.scene.sensors = tuple(new if s is sensor else s for s in cfg.scene.sensors)
      robot = cfg.scene.entities["robot"]
      robot.spec_fn = _lens_camera(robot.spec_fn, camera, matrix, width, height)
      colour = cfg.events["object_color"].params
      colour["ranges"] = {
        k: ((lo + hi) / 2,) * 2 for k, (lo, hi) in colour["ranges"].items()
      }
      if "goal_color" in cfg.events:
        goal = cfg.events["goal_color"].params
        goal["ranges"] = tuple(((lo + hi) / 2,) * 2 for lo, hi in goal["ranges"])
      if task in AT_REST:
        command = next(iter(cfg.commands.values()))
        command.object_pose_range.z = (AT_REST[task],) * 2

    self.env = make_env(task_id(task, RENDER_VARIANT), SCENE, count, modify=modify)

  def __call__(self, states: Any) -> Any:
    import cv2

    from vbrl.analysis.pairs import set_states

    env = self.env
    env.reset()
    set_states(env, self.task, states, rig=True)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    camera = next(s for s in env.scene.sensors.values() if hasattr(s.data, "rgb"))
    images = camera.data.rgb[: len(states)].cpu().numpy().astype(np.uint8)
    mapx, mapy = self.maps
    return [cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR) for image in images]

  def close(self) -> None:
    self.env.close()


def home_joints(count: int) -> Any:
  from vbrl.asset_zoo.robots.trossen_wxai.wxai_constants import _HOME_JOINT_POS

  return np.repeat(np.array([list(_HOME_JOINT_POS.values())]), count, 0)


def truths(task: str, generator: Any) -> tuple[Any, Any]:
  from vbrl.deployment.config import PUSH_CHAIN_GOAL_RANGE, PUSH_T_GOAL_RANGE
  from vbrl.tasks.push_chain.geometry import HINGE_LIMIT

  if task == "lift_cube":
    x = generator.uniform(0.30, 0.35, SAMPLES)
    y = generator.uniform(-0.10, 0.10, SAMPLES)
    yaw = generator.uniform(-math.pi, math.pi, SAMPLES)
    return np.tile(HOME_GOAL[task], (SAMPLES, 1)), np.c_[x, y, yaw]
  ranges = PUSH_CHAIN_GOAL_RANGE if task == "push_chain" else PUSH_T_GOAL_RANGE
  goal = np.stack([generator.uniform(lo, hi, SAMPLES) for lo, hi in ranges.values()], 1)
  std = (POSITION_STD, POSITION_STD) + (ANGLE_STD,) * (goal.shape[1] - 2)
  scale = generator.uniform(0.0, 1.0, (SAMPLES, 1))
  objects = goal + scale * generator.normal(0.0, std, goal.shape)
  objects[:, 3:] = objects[:, 3:].clip(-HINGE_LIMIT, HINGE_LIMIT)
  return goal, objects


def _fit(job: tuple) -> Any:
  import cv2

  from vbrl.rig.measure import measure_goal, measure_object, view_for

  cv2.setNumThreads(1)
  image, task, goal = job
  measure = measure_goal if goal else measure_object
  return measure(view_for(image), image, task)


def _angle(a: float, b: float, period: float = 2 * math.pi) -> float:
  return abs(math.remainder(a - b, period))


def pose_errors(task: str, fit: Any, truth: Any) -> dict[str, float]:
  fit, truth = np.asarray(fit, dtype=float), np.asarray(truth, dtype=float)
  options = [truth]
  if task == "push_chain":
    # A chain read from its other end is the same chain.
    options.append(
      np.array([truth[0], truth[1], truth[2] + math.pi, -truth[4], -truth[3]])
    )
  best = None
  for option in options:
    error = {"position_mm": 1000 * math.hypot(*(fit[:2] - option[:2]))}
    if task != "lift_cube":
      error["yaw_deg"] = math.degrees(_angle(fit[2], option[2]))
    for k in range(3, len(option)):
      error[f"hinge_{k - 2}_deg"] = math.degrees(_angle(fit[k], option[k]))
    if best is None or sum(error.values()) < sum(best.values()):
      best = error
  return best


def benchmark(task: str, resolution: str) -> list[dict]:
  from concurrent.futures import ProcessPoolExecutor
  from multiprocessing import get_context

  from vbrl.analysis.pairs import States
  from vbrl.rig.measure import overlap

  generator = np.random.default_rng(SEED)
  goals, objects = truths(task, generator)
  renderer = Renderer(
    task, "external_cam", Lens.load(EXTERNAL_SERIAL, resolution), BATCH
  )
  push = task != "lift_cube"
  futures = []
  with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
    for start in range(0, SAMPLES, BATCH):
      index = np.arange(start, min(start + BATCH, SAMPLES))
      joints = home_joints(len(index))
      states = States(joints, objects[index], goals[index])
      for image in renderer(states):
        futures.append([pool.submit(_fit, (image, task, False))])
      if push:
        hidden = objects[index].copy()
        hidden[:, 1] += 5.0
        for k, image in enumerate(renderer(States(joints, hidden, goals[index]))):
          futures[start + k].append(pool.submit(_fit, (image, task, True)))
      print(f"{task} {resolution} rendered {index[-1] + 1}/{SAMPLES}", flush=True)
    renderer.close()
    results = [[f.result() for f in pair] for pair in futures]
  rows = []
  for i, fits in enumerate(results):
    parts = [("object", fits[0], objects[i])]
    if push:
      parts.append(("goal", fits[1], goals[i]))
    for name, fit, truth in parts:
      pose = fit.pose[:-1] if name == "goal" else fit.pose
      row = {
        "task": task,
        "resolution": resolution,
        "sample": i,
        "part": name,
        **{f"true_{k}": float(v) for k, v in enumerate(truth)},
        **{f"fit_{k}": float(v) for k, v in enumerate(pose)},
        "iou": fit.iou,
        "accepted": fit.reliable,
      }
      if name == "goal":
        row["tape_offset_mm"] = 1000 * fit.pose[-1]
      if fit.reliable:
        row.update(pose_errors(task, pose, truth))
      rows.append(row)
    if push and fits[0].reliable and fits[1].reliable:
      true = overlap(task, objects[i], goals[i])
      measured = overlap(task, fits[0].pose, fits[1].pose[:-1])
      rows[-2].update(
        {
          "overlap_true": true,
          "overlap_fit": measured,
          "overlap_error_pp": 100 * abs(measured - true),
          "success_flip": (measured >= SUCCESS) != (true >= SUCCESS),
        }
      )
  return rows


def wrist_refinement(rows: list[dict]) -> list[dict]:
  # The cube's start as the real pipeline builds it: the 1280 x 720 external fit, here
  # displaced by the measured camera disagreement, then refined on the wrist frame at
  # home (dataset.fit_cubes_in_wrist), rendered from the true pose.
  from vbrl.analysis.dataset import fit_cubes_in_wrist
  from vbrl.analysis.pairs import States

  chosen = [r for r in rows if r["resolution"] == "1280x720" and r["accepted"]]
  truth = np.array([[r[f"true_{k}"] for k in range(3)] for r in chosen])
  start = np.array([[r[f"fit_{k}"] for k in range(3)] for r in chosen])
  start[:, :2] += WRIST_DISAGREEMENT_M
  goals = np.tile(HOME_GOAL["lift_cube"], (len(chosen), 1))
  renderer = Renderer("lift_cube", "cam", Lens.load(WRIST_SERIAL, "224"), BATCH)
  images = []
  for begin in range(0, len(chosen), BATCH):
    index = np.arange(begin, min(begin + BATCH, len(chosen)))
    states = States(home_joints(len(index)), truth[index], goals[index])
    images += renderer(states)
  renderer.close()
  states = States(home_joints(len(chosen)), start, goals)
  meta = [{"trial": str(r["sample"]), "fit": "start"} for r in chosen]
  offsets = fit_cubes_in_wrist(images, states, meta)
  out = []
  for r, s, t, o in zip(chosen, start, truth, offsets, strict=True):
    out.append(
      {
        "task": "lift_cube",
        "resolution": "wrist 224",
        "sample": r["sample"],
        "part": "cube, wrist refined",
        **{f"true_{k}": float(v) for k, v in enumerate(t)},
        **{f"fit_{k}": float(v) for k, v in enumerate((*(s[:2] + o), s[2]))},
        "accepted": True,
        "before_mm": 1000 * math.hypot(*(s[:2] - t[:2])),
        "position_mm": 1000 * math.hypot(*(s[:2] + o - t[:2])),
      }
    )
  return out


def samples_path(task: str) -> Path:
  return OUT / f"samples_{task}.csv"


def build(task: str, force: bool) -> Path:
  from vbrl.analysis.behavior import write_csv

  path = samples_path(task)
  if path.is_file() and not force:
    return path
  OUT.mkdir(parents=True, exist_ok=True)
  rows = []
  for resolution in RESOLUTIONS:
    rows += benchmark(task, resolution)
  if task == "lift_cube":
    rows += wrist_refinement(rows)
  columns = list(dict.fromkeys(k for r in rows for k in r))
  return write_csv(path, [{k: r.get(k, "") for k in columns} for r in rows])


ERRORS = (
  ("position_mm", "Position (mm)"),
  ("yaw_deg", r"Yaw ($^\circ$)"),
  ("hinge_1_deg", r"Hinge 1 ($^\circ$)"),
  ("hinge_2_deg", r"Hinge 2 ($^\circ$)"),
  ("overlap_error_pp", "Overlap (pp)"),
)
PART_NAMES = {
  ("lift_cube", "object"): "Cube",
  ("lift_cube", "cube, wrist refined"): "Cube, wrist refined",
  ("push_t", "object"): "T",
  ("push_chain", "object"): "Chain",
}


def part_name(task: str, part: str) -> str:
  return PART_NAMES.get((task, part), "Goal marker")


def summary(rows: dict[str, list[dict]]) -> list[dict]:
  out = []
  for task, mine in rows.items():
    groups = dict.fromkeys((r["resolution"], r["part"]) for r in mine)
    for resolution, part in groups:
      chosen = [r for r in mine if (r["resolution"], r["part"]) == (resolution, part)]
      accepted = [r for r in chosen if r["accepted"] == "True"]
      row = {
        "task": task,
        "part": part_name(task, part),
        "resolution": resolution,
        "samples": len(chosen),
        "accepted": len(accepted),
      }
      for key, _ in (("before_mm", ""), *ERRORS):
        values = np.array([float(r[key]) for r in accepted if r.get(key, "") != ""])
        if len(values):
          row[f"{key}_mean"] = float(values.mean())
          row[f"{key}_std"] = float(values.std(ddof=1))
      flips = [r["success_flip"] for r in accepted if r.get("success_flip", "") != ""]
      if flips:
        row["success_flips"] = sum(f == "True" for f in flips)
        row["overlap_pairs"] = len(flips)
      out.append(row)
  return out


def table(rows: dict[str, list[dict]]) -> Path:
  from vbrl.analysis import plot_style as style
  from vbrl.analysis.behavior import write_csv

  out = summary(rows)
  columns = list(dict.fromkeys(k for r in out for k in r))
  write_csv(
    OUT / "table_measurement_sim.csv", [{k: r.get(k, "") for k in columns} for r in out]
  )

  def cell(r: dict, key: str, digits: int) -> str:
    if f"{key}_mean" not in r:
      return "--"
    return f"{r[f'{key}_mean']:.{digits}f} $\\pm$ {r[f'{key}_std']:.{digits}f}"

  lines = [
    r"\begin{tabular}{lllr" + "c" * len(ERRORS) + "r}",
    r"\toprule",
    "Task & Object & Image & Accepted & "
    + " & ".join(label for _, label in ERRORS)
    + r" & Flips \\",
    r"\midrule",
  ]
  previous = None
  for r in out:
    if previous and previous != r["task"]:
      lines.append(r"\midrule")
    previous = r["task"]
    image = {"1280x720": r"1280 $\times$ 720", "224": "224 crop"}.get(
      r["resolution"], "wrist, 224"
    )
    position = cell(r, "position_mm", 2)
    if "before_mm_mean" in r:
      position = f"{cell(r, 'before_mm', 2)} $\\to$ {position}"
    flips = f"{r['success_flips']}/{r['overlap_pairs']}" if "success_flips" in r else ""
    lines.append(
      f"{style.TASKS[r['task']].name} & {r['part']} & {image} & "
      f"{r['accepted']}/{r['samples']} & {position} & "
      + " & ".join(cell(r, k, 2) for k, _ in ERRORS[1:])
      + f" & {flips} \\\\"
    )
  lines += [
    r"\bottomrule",
    r"\end{tabular}",
    "% Absolute errors of accepted fits, mean +- std; overlap and flips over samples"
    " with both fits accepted. Wrist refined: from the external fit displaced by the"
    " measured 6 mm camera disagreement to the refined position.",
    "",
  ]
  tex = OUT / "table_measurement_sim.tex"
  tex.write_text("\n".join(lines))
  return tex


def figure(rows: dict[str, list[dict]]) -> Path:
  from vbrl.analysis import plot_style as style

  plt = style.setup()
  tasks = [t for t in TASKS if t in rows]
  figure, axes = plt.subplots(
    2,
    len(tasks),
    figsize=(style.FULL_WIDTH, 10.0 * style.CM),
    squeeze=False,
    gridspec_kw={"width_ratios": [{"push_chain": 1.9}.get(t, 1.0) for t in tasks]},
  )
  shades = {"1280x720": "#2a78d6", "224": "#eb6834", "wrist 224": "#1baf7a"}
  for column, task in enumerate(tasks):
    mine = [r for r in rows[task] if r["accepted"] == "True"]
    groups = list(dict.fromkeys((r["part"], r["resolution"]) for r in mine))
    for row, keys in enumerate(
      (("position_mm",), ("yaw_deg", "hinge_1_deg", "hinge_2_deg"))
    ):
      axis = axes[row, column]
      data, positions, colors, ticks, spans = [], [], [], [], []
      x = 0.0
      for part, resolution in groups:
        first = x
        for key in keys:
          values = [
            float(r[key])
            for r in mine
            if (r["part"], r["resolution"]) == (part, resolution)
            and r.get(key, "") != ""
          ]
          if not values:
            continue
          data.append(values)
          positions.append(x)
          colors.append(shades[resolution])
          label = {"Cube, wrist refined": "Wrist", "Goal marker": "Goal"}.get(
            part_name(task, part), part_name(task, part)
          )
          if key != "position_mm":
            short = {"yaw_deg": "yaw", "hinge_1_deg": "h1", "hinge_2_deg": "h2"}[key]
            label = short if task == "push_chain" else label
          ticks.append(label)
          x += 1.0
        if x > first:
          spans.append((first, x - 1.0, part_name(task, part)))
        if row == 1 and task == "push_chain":
          x += 0.5
      if not data:
        axis.set_axis_off()
        continue
      box = axis.boxplot(
        data,
        positions=positions,
        widths=0.6,
        showfliers=False,
        patch_artist=True,
        medianprops={"lw": 0},
        showmeans=True,
        meanprops={
          "marker": "o",
          "markersize": 3,
          "markerfacecolor": style.INK,
          "markeredgecolor": style.INK,
        },
      )
      for patch, color in zip(box["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor(color)
      axis.set_xticks(positions)
      if row == 1 and task == "push_chain":
        axis.set_xticklabels(ticks, fontsize=style.TICK_SIZE - 2)
        for low, high, name in spans:
          axis.text(
            (low + high) / 2,
            -0.17,
            name.replace("Goal marker", "Goal"),
            ha="center",
            va="top",
            fontsize=style.TICK_SIZE,
            transform=axis.get_xaxis_transform(),
          )
      else:
        axis.set_xticklabels(ticks, rotation=35, ha="right")
      if column == 0 or (row == 1 and column == 1 and tasks[0] == "lift_cube"):
        axis.set_ylabel(("Position error (mm)", r"Yaw and hinge error ($^\circ$)")[row])
      if row == 0:
        axis.set_title(style.TASKS[task].name, fontsize=style.LABEL_SIZE)
      style.hgrid(axis)
      style.clean_axes(axis)
  from matplotlib.patches import Patch

  handles = [
    Patch(facecolor=shades["1280x720"], alpha=0.7, label=r"1280 $\times$ 720 still"),
    Patch(facecolor=shades["224"], alpha=0.7, label="224 crop"),
    Patch(facecolor=shades["wrist 224"], alpha=0.7, label="Wrist, refined"),
  ]
  figure.legend(
    handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=style.TICK_SIZE
  )
  figure.tight_layout(rect=(0, 0.05, 1, 1))
  return style.save(figure, OUT / "fig_measurement_sim.pdf")


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import read_csv

  parser = argparse.ArgumentParser(
    description="The rig fit on rendered frames of known poses, both fit resolutions."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    print(build(task, args.force), flush=True)
  rows = {t: read_csv(samples_path(t)) for t in TASKS if samples_path(t).is_file()}
  print(table(rows))
  print(figure(rows))


if __name__ == "__main__":
  main()


__all__ = [
  "OUT",
  "RESOLUTIONS",
  "Lens",
  "Renderer",
  "build",
  "pose_errors",
  "samples_path",
]
