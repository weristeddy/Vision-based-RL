from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT as BEHAVIOR
from vbrl.analysis.behavior import REAL_RESULTS, deployed, read_csv, write_csv

OUT = style.RESULTS / "figures_thesis"
CACHE = style.ANALYSIS.parent / "figures_thesis"
TASKS = ("lift_cube", "push_t", "push_chain")
CAMERA = {"lift_cube": "wrist", "push_t": "external", "push_chain": "external"}
PAIR_TASK = "push_t"
CANDIDATES = 6
# Figure 2: each task's first real trial of the Scratch ViT (goal 1, start 1).
TASK_VARIANT = "CompactVit-Svea"
ENVIRONMENTS = 32
# One calm accent for arrows; the students in their variant colors.
ACCENT = "#5b7fa6"
STUDENTS = (
  ("Scratch CNN", "NatureCnn-FlattenRelu"),
  ("Scratch ViT", "CompactVit-Svea"),
  (r"R3M ($\pm$ AFA)", "R3MResNet50-Global"),
  (r"DINOv2 ($\pm$ AFA)", "DinoV2ViTS14-Global"),
)
BORDER = "#c9c7c1"


def pair_ranking() -> list[dict]:
  # The HiResCAM example's visibility rule (object, gripper and goal visible, no two
  # within 2 px), then nearest the task's mean object IoU of twin and real image.
  from vbrl.analysis.feature_analysis import _read
  from vbrl.analysis.mechanism import OUT as MECHANISM
  from vbrl.analysis.plots.fig_saliency_main import candidates

  rows = _read(MECHANISM / f"offsets_pairs_{PAIR_TASK}.csv.gz")
  iou = np.array([float(r["object_iou"]) for r in rows])
  mean = float(np.nanmean(iou))
  keep, _ = candidates(PAIR_TASK)
  order = sorted(keep, key=lambda k: abs(iou[k] - mean))
  return [
    {
      "rank": r,
      "pair": int(k),
      "trial": rows[k]["trial"],
      "object_iou": float(iou[k]),
      "task_mean_iou": mean,
      "candidates": len(keep),
    }
    for r, k in enumerate(order, start=1)
  ]


def pair_images(pair: int) -> tuple[Any, Any, int]:
  from vbrl.analysis.dataset import folder

  real = np.load(folder(PAIR_TASK) / "real.npz")
  twin = np.load(folder(PAIR_TASK) / "real_sim.npz")
  return (
    twin["obs_camera"][pair].transpose(1, 2, 0),
    real["obs_camera"][pair].transpose(1, 2, 0),
    int(real["step"][pair]),
  )


def simulate(task: str, trial: str) -> Any:
  # The real trial's frame 0 rendered as its twin: the calibrated camera with the real
  # intrinsics and no training jitter, the calibrated table, the joints interpolated
  # to the exposure, the start (Cube Lifting: with the wrist-camera shift) and goal;
  # ENVIRONMENTS copies in the training scene, each with its own textures and lights.
  import json

  from vbrl.analysis.control import configurations
  from vbrl.analysis.dataset import TRAINING, render_set
  from vbrl.analysis.pairs import States, _exposure_ms, frame_joints, sim_joints

  config = next(c for c in configurations(task) if c["trial"] == trial)
  folder = REAL_RESULTS / task / trial
  episode = json.loads((folder / "episode.json").read_text())
  trace = np.load(folder / "trace.npz")
  joints = sim_joints(frame_joints(trace, _exposure_ms(episode, episode["camera"])))[0]
  states = States(
    np.repeat(joints[None], ENVIRONMENTS, 0),
    np.repeat(np.asarray(config["object"], dtype=float)[None], ENVIRONMENTS, 0),
    np.repeat(np.asarray(config["target"], dtype=float)[None], ENVIRONMENTS, 0),
  )
  out = render_set(task, TRAINING, states, keep_masks=False, rig=True)
  return out["obs_camera"].transpose(0, 2, 3, 1)


def first_trial(task: str) -> str:
  rows = [
    r
    for r in read_csv(BEHAVIOR / f"real_trials_{task}.csv")
    if r["variant"] == TASK_VARIANT
  ]
  return min(rows, key=lambda r: (int(r["goal"]), int(r["start"])))["trial"]


def frames(force: bool = False) -> dict:
  path = CACHE / "frames.npz"
  if path.is_file() and not force:
    data = np.load(path)
    if all(f"{t}_sims" in data.files for t in TASKS):
      return {k: data[k] for k in data.files}
  out = {}
  for task in TASKS:
    trial = first_trial(task)
    out[f"{task}_sims"] = simulate(task, trial)
    out[f"{task}_trial"] = np.array(trial)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, **out)
  return out


def real_start(task: str, trial: str) -> Any:
  trace = np.load(REAL_RESULTS / task / trial / "trace.npz")
  return trace[f"{CAMERA[task]}_frames"][0]


def _linear(image: Any) -> Any:
  v = image.astype(np.float64) / 255.0
  return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb(v: Any) -> Any:
  v = np.clip(v, 0.0, 1.0)
  out = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
  return np.round(255 * out).astype(np.uint8)


def table_color(image: Any) -> Any:
  # Mean linear RGB of the bare table: neither the red object, the green tape nor
  # the dark arm (green chromaticity near the median, brighter than the 30th
  # percentile).
  from vbrl.rig.measure import CHROMATICITY_MARGIN

  rgb = image.astype(np.float32)
  intensity = rgb.sum(-1)
  green = rgb[..., 1] / np.maximum(intensity, 1.0)
  bright = intensity > np.percentile(intensity, 30)
  table = bright & (np.abs(green - np.median(green[bright])) < CHROMATICITY_MARGIN / 2)
  return _linear(image)[table].mean(0)


def gains(images: list[Any]) -> tuple[list[Any], Any]:
  # Display only: one gain per channel in linear RGB brings every image's table to
  # the images' mean table color (white balance and exposure, as a camera sets them).
  colors = [table_color(i) for i in images]
  target = np.mean(colors, axis=0)
  return [target / c for c in colors], target


def apply(image: Any, gain: Any) -> Any:
  return _srgb(_linear(image) * gain)


GREEN_SLACK, GREEN_PIXELS = 1.1, 20


def green_pixels(image: Any) -> int:
  # The rig's tape rule: green chromaticity above the image's median by the margin.
  from vbrl.rig.measure import CHROMATICITY_MARGIN

  rgb = image.astype(np.float32)
  green = rgb[..., 1] / np.maximum(rgb.sum(-1), 1.0)
  return int((green - np.median(green) > CHROMATICITY_MARGIN).sum())


def woodlike(sims: Any, offset: int, target: Any) -> tuple[Any, int]:
  # Each task draws from its own environments (every third, from its column), so the
  # table textures differ; of those, the render whose table color is nearest the
  # real tables' (after the display filter).
  own = np.arange(offset, len(sims), len(TASKS))

  def distance(color: Any) -> float:
    # Wood tone first (chromaticity), then brightness: a blown-out white table is
    # bright like the real one but has no color.
    tone = np.linalg.norm(color / color.sum() - target / target.sum())
    return 10 * tone + abs(np.log(color.sum() / target.sum()))

  scores = [distance(table_color(sims[k])) for k in own]
  # A blown-out render has no table pixels left to measure; a greenish wood would be
  # mistaken for the tape. Every copy shows the same state, so green beyond the
  # tape's comes from the texture.
  green = np.array([green_pixels(image) for image in sims])
  # A blown-out copy shows no tape at all: the quartile is the tape alone.
  limit = GREEN_SLACK * np.percentile(green, 25) + GREEN_PIXELS
  scores = [
    np.inf if np.isnan(v) or green[k] > limit else v
    for k, v in zip(own, scores, strict=True)
  ]
  k = int(own[int(np.argmin(scores))])
  return sims[k], k


def _image(axis: Any, image: Any) -> None:
  axis.imshow(image, interpolation="none")
  axis.set_xticks([])
  axis.set_yticks([])
  for spine in axis.spines.values():
    spine.set_visible(True)
    spine.set_color(BORDER)
    spine.set_linewidth(0.6)


def task_images(data: dict) -> dict:
  reals = [real_start(t, str(data[f"{t}_trial"])) for t in TASKS]
  factor, target = gains(reals)
  out: dict[str, Any] = {"target": target}
  for c, task in enumerate(TASKS):
    out[f"{task}_trial"] = str(data[f"{task}_trial"])
    out[f"{task}_real"] = apply(reals[c], factor[c])
    out[f"{task}_sim"], out[f"{task}_env"] = woodlike(data[f"{task}_sims"], c, target)
  return out


def intro(images: dict, pair: int) -> Any:
  from matplotlib.colors import to_rgba
  from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

  plt = style.setup()
  sim, real, _ = pair_images(pair)
  figure = plt.figure(figsize=(style.FULL_WIDTH, 7.8 * style.CM))
  outer = figure.add_gridspec(1, 2, width_ratios=(1, 1.05), wspace=0.12)
  left = outer[0].subgridspec(1, 2, wspace=0.06)
  for c, (label, image) in enumerate((("Simulation", sim), ("Real robot", real))):
    axis = figure.add_subplot(left[0, c])
    _image(axis, image)
    axis.set_title(label, fontsize=style.LABEL_SIZE, pad=4)
  figure.text(0.005, 0.97, "(a)", fontsize=style.PANEL_SIZE, va="top")
  figure.text(0.49, 0.97, "(b)", fontsize=style.PANEL_SIZE, va="top")

  axis = figure.add_subplot(outer[1])
  axis.set_xlim(-0.2, 12.6)
  axis.set_ylim(-2.6, 11.3)
  axis.set_aspect("equal")
  axis.axis("off")

  def box(x: float, y: float, w: float, h: float, color: str) -> None:
    axis.add_patch(
      FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.3",
        fc=to_rgba(color, 0.12),
        ec=color,
        lw=0.8,
      )
    )

  def text(x: float, y: float, words: str, **kwargs: Any) -> None:
    settings = {
      "ha": "center",
      "va": "center",
      "fontsize": style.TICK_SIZE,
      "color": style.INK,
      **kwargs,
    }
    axis.text(x, y, words, **settings)

  def arrow(a: tuple, b: tuple) -> None:
    axis.add_patch(
      FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=ACCENT)
    )

  box(0.0, 5.4, 4.2, 4.6, style.TEACHER_COLOR)
  text(2.1, 8.7, "State-based\nteacher (PPO)")
  text(
    2.1, 6.6, "object pose,\njoint positions", style="italic", color=style.AXIS_COLOR
  )
  centers = (9.6, 8.2, 6.8, 5.4)
  for y, (name, variant) in zip(centers, STUDENTS, strict=True):
    box(5.8, y - 0.55, 6.6, 1.1, style.VARIANTS[variant].color)
    text(9.1, y, name)
    arrow((4.3, 7.7), (5.7, y))
  text(3.6, 10.8, "distillation (DAgger)", color=ACCENT)
  for c, task in enumerate(TASKS):
    x = 0.4 + c * 4.3
    inset = axis.inset_axes((x, 0.9, 3.4, 3.4), transform=axis.transData)
    _image(inset, images[f"{task}_sim"])
    text(x + 1.7, 0.6, style.TASKS[task].name.replace(" ", "\n"), va="top")
  arrow((0.4, -1.3), (12.4, -1.3))
  text(6.4, -1.75, "increasing visual demand", va="top", color=style.AXIS_COLOR)
  return style.save(figure, OUT / "fig_intro_overview.pdf")


def candidates_sheet(ranking: list[dict], chosen: int) -> tuple[Any, list[dict]]:
  plt = style.setup()
  shown = [dict(r) for r in ranking if r["pair"] != chosen][:CANDIDATES]
  figure, axes = plt.subplots(
    len(shown), 2, figsize=(8.0 * style.CM, 3.6 * len(shown) * style.CM)
  )
  for row, r in zip(axes, shown, strict=True):
    sim, real, step = pair_images(r["pair"])
    r["step"] = step
    for axis, image in zip(row, (sim, real), strict=True):
      _image(axis, image)
    row[0].set_ylabel(
      f"pair {r['pair']}\n{r['trial'].replace('/', ' / ')}\n"
      f"step {step}, IoU {r['object_iou']:.2f}",
      fontsize=style.TICK_SIZE - 1,
    )
  axes[0, 0].set_title("Simulation", fontsize=style.LABEL_SIZE)
  axes[0, 1].set_title("Real robot", fontsize=style.LABEL_SIZE)
  figure.tight_layout()
  return style.save(figure, OUT / "fig_intro_candidates.pdf"), shown


TABLE_COLOR, ARM_COLOR, ARM_FILL = "#d9bd94", "#4a4946", "#8d8b86"


def rig() -> dict:
  # The rig in side view (x forward, z up, arm's base frame): the measured robot
  # model at home, the calibrated cameras and table height, and the training range
  # of the pushing tasks' objects.
  import mujoco

  from vbrl.analysis.appendix.common import representative
  from vbrl.analysis.pairs import table_plane
  from vbrl.asset_zoo.robots.trossen_wxai import WXAI_MEASURED_XML
  from vbrl.asset_zoo.robots.trossen_wxai.wxai_constants import _HOME_JOINT_POS
  from vbrl.deployment.config import TABLE_Z_BASE_M

  model = mujoco.MjModel.from_xml_path(str(WXAI_MEASURED_XML))
  data = mujoco.MjData(model)
  data.qpos[:] = list(_HOME_JOINT_POS.values())
  mujoco.mj_kinematics(model, data)
  mujoco.mj_camlight(model, data)
  points = {
    n: data.body(n).xpos[[0, 2]]
    for n in ("link_2", "link_3", "link_4", "link_6", "carriage_left")
  }
  points["tip"] = data.site("ee_site").xpos[[0, 2]]
  cameras = {}
  for name in ("external_cam", "cam"):
    camera = data.cam(name)
    view = -camera.xmat.reshape(3, 3)[:, 2]
    cameras[name] = (camera.xpos[[0, 2]], view[[0, 2]], float(model.cam(name).fovy[0]))
  command = next(
    iter(
      representative("push_t", TASK_VARIANT)["config"]["env_cfg"]["commands"].values()
    )
  )
  return {
    "points": points,
    "cameras": cameras,
    # The calibrated table height at the arm's base; drawn flat.
    "table_z": table_plane()[0] + TABLE_Z_BASE_M,
    "workspace": command["object_pose_range"]["x"],
  }


def _segment(axis: Any, a: Any, b: Any, width: float) -> None:
  for color, lw in ((ARM_COLOR, width), (ARM_FILL, width - 2.2)):
    axis.plot(
      [a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="round", zorder=3
    )


def schematic(axis: Any) -> None:
  from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

  geometry = rig()
  z0, p = geometry["table_z"], geometry["points"]
  left, right = -0.12, 0.98
  axis.add_patch(
    Rectangle((left, z0 - 0.035), right - left, 0.035, fc=TABLE_COLOR, ec="none")
  )
  lo, hi = geometry["workspace"]
  axis.plot([lo, hi], [z0 + 0.004] * 2, color=ACCENT, lw=2.4, solid_capstyle="butt")
  # Pedestal up to the shoulder joint.
  shoulder = p["link_2"]
  axis.add_patch(
    FancyBboxPatch(
      (-0.045, z0),
      0.09,
      shoulder[1] - z0,
      boxstyle="round,pad=0,rounding_size=0.012",
      fc=ARM_FILL,
      ec=ARM_COLOR,
      lw=1.0,
      zorder=2,
    )
  )
  _segment(axis, shoulder, p["link_3"], 7.0)
  _segment(axis, p["link_3"], p["link_4"], 6.0)
  _segment(axis, p["link_4"], p["link_6"], 5.0)
  _segment(axis, p["link_6"], p["carriage_left"], 6.5)
  tip, carriage = p["tip"], p["carriage_left"]
  for side in (-1, 1):
    finger = np.array([carriage[0] + side * 0.012, carriage[1]])
    end = np.array([tip[0] + side * 0.012, tip[1]])
    axis.plot(
      [finger[0], end[0]],
      [finger[1], end[1]],
      color=ARM_COLOR,
      lw=1.6,
      solid_capstyle="round",
      zorder=3,
    )
  for joint in ("link_2", "link_3", "link_4"):
    axis.add_patch(Circle(p[joint], 0.013, fc="white", ec=ARM_COLOR, lw=1.0, zorder=4))
  for position, view, fovy in geometry["cameras"].values():
    half = np.radians(fovy / 2)
    for sign in (-1, 1):
      c, s = np.cos(sign * half), np.sin(sign * half)
      ray = np.array([c * view[0] - s * view[1], s * view[0] + c * view[1]])
      t = (z0 - position[1]) / ray[1]
      end = position + t * ray
      axis.plot(
        [position[0], end[0]],
        [position[1], end[1]],
        color=ACCENT,
        lw=0.6,
        ls=(0, (3, 2)),
        zorder=1,
      )
    axis.plot(*position, marker="s", ms=4.5, color=ACCENT, zorder=5)
  ext, wrist = geometry["cameras"]["external_cam"][0], geometry["cameras"]["cam"][0]
  kind = {"fontsize": style.TICK_SIZE, "color": style.INK}
  axis.annotate(
    "external\ncamera",
    ext,
    xytext=(-2, 7),
    textcoords="offset points",
    ha="center",
    va="bottom",
    **kind,
  )
  axis.annotate(
    "wrist\ncamera",
    wrist,
    xytext=(9, -3),
    textcoords="offset points",
    ha="left",
    va="top",
    **kind,
  )
  axis.text((lo + hi) / 2, z0 - 0.06, "workspace", ha="center", va="top", **kind)
  axis.set_xlim(left, right)
  axis.set_ylim(z0 - 0.12, 0.6)
  axis.set_aspect("equal")
  axis.axis("off")


def tasks(images: dict) -> Any:
  plt = style.setup()
  figure = plt.figure(figsize=(style.FULL_WIDTH, 6.6 * style.CM))
  grid = figure.add_gridspec(
    2, 4, width_ratios=(1, 1, 1, 1.75), wspace=0.05, hspace=0.07
  )
  for c, task in enumerate(TASKS):
    for r, (label, key) in enumerate((("Simulation", "sim"), ("Real robot", "real"))):
      axis = figure.add_subplot(grid[r, c])
      _image(axis, images[f"{task}_{key}"])
      if r == 0:
        axis.set_title(style.TASKS[task].name, fontsize=style.LABEL_SIZE, pad=4)
      if c == 0:
        axis.set_ylabel(label, fontsize=style.LABEL_SIZE)
  schematic(figure.add_subplot(grid[:, 3]))
  return style.save(figure, OUT / "fig_tasks.pdf")


def preview(name: str, dpi: int = 300) -> Any:
  # A PNG at the printed size, to look at before finishing.
  import subprocess

  target = CACHE / f"{name}_preview"
  subprocess.run(
    [
      "pdftoppm",
      "-png",
      "-r",
      str(dpi),
      "-singlefile",
      str(OUT / f"{name}.pdf"),
      str(target),
    ],
    check=True,
  )
  return target.with_suffix(".png")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Thesis overview and task figures.")
  parser.add_argument(
    "--force", action="store_true", help="render the simulation again"
  )
  parser.add_argument("--pair", type=int, help="panel (a): this pair, not the rule's")
  args = parser.parse_args(argv)
  images = task_images(frames(args.force))
  ranking = pair_ranking()
  pair = args.pair if args.pair is not None else ranking[0]["pair"]
  print(intro(images, pair))
  sheet, shown = candidates_sheet(ranking, pair)
  print(sheet)
  print(tasks(images))
  for name in ("fig_intro_overview", "fig_tasks", "fig_intro_candidates"):
    print(preview(name))
  chosen = next(r for r in ranking if r["pair"] == pair)
  _, _, step = pair_images(pair)
  sources = [
    {
      "figure": "fig_intro_overview (a)",
      "source": f"{PAIR_TASK} pair {pair} ({chosen['trial']}, step {step}), "
      "real.npz / real_sim.npz",
      "note": f"object IoU {chosen['object_iou']:.3f}, task mean "
      f"{chosen['task_mean_iou']:.3f}, rank {chosen['rank']} of "
      f"{chosen['candidates']} candidates",
    }
  ]
  sources += [
    {
      "figure": "fig_intro_candidates",
      "source": f"{PAIR_TASK} pair {r['pair']} ({r['trial']}, step {r['step']})",
      "note": f"object IoU {r['object_iou']:.3f}, rank {r['rank']}",
    }
    for r in shown
  ]
  sources += [
    {
      "figure": f"fig_tasks and fig_intro_overview (b), {task}",
      "source": f"real: frame 0 of {images[f'{task}_trial']} ({CAMERA[task]} camera), "
      f"display filter; simulation: the frame rendered as its twin (calibrated camera) in the training scene, "
      f"distribution, seed 0, environment {images[f'{task}_env']} of {ENVIRONMENTS}",
      "note": f"policy run {deployed(task)[TASK_VARIANT]}",
    }
    for task in TASKS
  ]
  print(write_csv(OUT / "sources.csv", sources))


if __name__ == "__main__":
  main()


__all__ = ["frames", "intro", "pair_ranking", "tasks"]
