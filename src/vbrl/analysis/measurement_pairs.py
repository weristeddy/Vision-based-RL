from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.measurement_benchmark import OUT, WRIST_SERIAL, Lens

TASKS = ("lift_cube", "push_t", "push_chain")
PARTS = ("object", "arm")
# The object's mid-height: its pixel offsets are read on the table plane there.
OBJECT_HEIGHT_M = {"lift_cube": 0.02, "push_t": 0.012, "push_chain": 0.015}
OBJECT_COLOR, GRIPPER_COLOR = "#2a78d6", "#eb6834"


def _views(task: str, joints: Any) -> list[Any]:
  # The real camera of each pair as an ExternalView: the external camera's crop, or
  # the wrist camera placed by the frame's joints.
  import dataclasses

  import mujoco

  from vbrl.asset_zoo.robots.trossen_wxai import WXAI_MEASURED_XML
  from vbrl.rig.calibration import CV_TO_MUJOCO, transform
  from vbrl.rig.view import ExternalView

  external = ExternalView.load(424, 240).cropped(224)
  if task != "lift_cube":
    return [external] * len(joints)
  lens = Lens.load(WRIST_SERIAL, "224")
  model = mujoco.MjModel.from_xml_path(str(WXAI_MEASURED_XML))
  data = mujoco.MjData(model)
  views = []
  for q in joints:
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    camera = data.cam("cam")
    pose = transform(camera.xmat.reshape(3, 3) @ CV_TO_MUJOCO, camera.xpos)
    views.append(
      dataclasses.replace(
        external, matrix=lens.matrix, distortion=lens.distortion, pose=pose
      )
    )
  return views


def _gripper_depths(joints: Any, views: list) -> Any:
  from vbrl.analysis.pairs import gripper_centres
  from vbrl.deployment.config import TABLE_Z_BASE_M

  gripper = gripper_centres(joints)[0] + np.array([0.0, 0.0, TABLE_Z_BASE_M])
  return np.array(
    [
      (np.linalg.inv(v.pose) @ np.append(g, 1.0))[2]
      for v, g in zip(views, gripper, strict=True)
    ]
  )


def _mm(view: Any, part: str, scale: float, a: Any, b: Any) -> float:
  # Object: both pixels onto the table plane at its mid-height (scale). Arm: at the
  # gripper center's depth from the camera (scale).
  if np.isnan(a).any() or np.isnan(b).any():
    return float("nan")
  if part == "arm":
    focal = (view.matrix[0, 0] + view.matrix[1, 1]) / 2
    return 1000 * float(np.linalg.norm(np.subtract(a, b))) * scale / focal
  return 1000 * float(
    np.linalg.norm(view.on_table(a, scale)[:2] - view.on_table(b, scale)[:2])
  )


def measure(task: str) -> list[dict]:
  from vbrl.analysis.alignment import _centroid, best_shift, segment_object
  from vbrl.analysis.arm_mask import arm_masks
  from vbrl.analysis.dataset import folder

  # Loaded once: indexing an npz file decompresses the whole array on every access.
  real, twin = (np.load(folder(task) / f"{n}.npz") for n in ("real", "real_sim"))
  real = {k: real[k] for k in ("obs_camera", "joints", "trial", "step")}
  twin = {k: twin[k] for k in ("object_masks", "robot_masks")}
  views = _views(task, real["joints"])
  scales = {
    "object": np.full(len(views), OBJECT_HEIGHT_M[task]),
    "arm": _gripper_depths(real["joints"], views),
  }
  arms = arm_masks(task)
  rows = []
  for k in range(len(real["trial"])):
    for part in PARTS:
      if part == "object":
        observed = segment_object(task, real["obs_camera"][k])
        model = twin["object_masks"][k]
      else:
        observed, model = arms[k], twin["robot_masks"][k]
      dx, dy, iou, aligned = best_shift(observed, model)
      seen, rendered = _centroid(observed), _centroid(model)
      moved = rendered + (dx, dy)
      view, scale = views[k], scales[part][k]
      rows.append(
        {
          "task": task,
          "pair": k,
          "trial": str(real["trial"][k]),
          "step": int(real["step"][k]),
          "part": part,
          "iou": iou,
          "iou_aligned": aligned,
          "shift_dx_px": dx,
          "shift_dy_px": dy,
          "shift_px": float(np.hypot(dx, dy)),
          "offset_px": float(np.linalg.norm(seen - rendered)),
          "offset_aligned_px": float(np.linalg.norm(seen - moved)),
          "scale_mm": 1000 * float(scale),
          "offset_mm": _mm(view, part, scale, seen, rendered),
          "offset_aligned_mm": _mm(view, part, scale, seen, moved),
          "shift_mm": _mm(view, part, scale, rendered, moved),
        }
      )
  return rows


def check(task: str, rows: list[dict]) -> int:
  # The stored per-pair offsets (alignment.py) from the same masks and search.
  from vbrl.analysis.feature_analysis import _read
  from vbrl.analysis.mechanism import OUT as MECHANISM

  stored = _read(MECHANISM / f"offsets_pairs_{task}.csv.gz")
  mismatched = 0
  for r in rows:
    s = stored[r["pair"]]
    for ours, theirs in (
      ("iou", "iou"),
      ("iou_aligned", "iou_aligned"),
      ("shift_dx_px", "shift_dx_px"),
      ("shift_dy_px", "shift_dy_px"),
      ("offset_px", "centroid_px"),
    ):
      a, b = float(r[ours]), float(s[f"{r['part']}_{theirs}"])
      if not (np.isnan(a) and np.isnan(b)) and abs(a - b) > 1e-6:
        mismatched += 1
  return mismatched


def path(task: str) -> Path:
  return OUT / f"pairs_{task}.csv"


def build(task: str, force: bool) -> Path:
  from vbrl.analysis.behavior import write_csv

  if path(task).is_file() and not force:
    return path(task)
  rows = measure(task)
  mismatched = check(task, rows)
  if mismatched:
    raise SystemExit(f"{task}: {mismatched} values differ from offsets_pairs_{task}.")
  return write_csv(path(task), rows)


MEASURES = (
  ("iou", "IoU", 1.0, 2),
  ("iou_aligned", "IoU, aligned", 1.0, 2),
  ("offset_px", "Offset (px)", 1.0, 1),
  ("offset_mm", "Offset (mm)", 1.0, 1),
  ("shift_px", "Best shift (px)", 1.0, 1),
  ("offset_aligned_px", "Offset, aligned (px)", 1.0, 1),
  ("offset_aligned_mm", "Offset, aligned (mm)", 1.0, 1),
)


def summary(rows: dict[str, list[dict]]) -> list[dict]:
  out = []
  for task, mine in rows.items():
    for part in PARTS:
      chosen = [r for r in mine if r["part"] == part and r["iou"] != ""]
      values = {k: np.array([float(r[k]) for r in chosen]) for k, *_ in MEASURES}
      valid = ~np.isnan(values["iou"])
      row = {"task": task, "part": part, "pairs": int(valid.sum())}
      for key, *_ in MEASURES:
        v = values[key][valid]
        row[f"{key}_mean"], row[f"{key}_std"] = float(v.mean()), float(v.std(ddof=1))
      out.append(row)
  return out


def table(rows: dict[str, list[dict]]) -> Path:
  from vbrl.analysis import plot_style as style
  from vbrl.analysis.behavior import write_csv

  out = summary(rows)
  write_csv(OUT / "table_measurement_pairs.csv", out)
  lines = [
    r"\begin{tabular}{llr" + "c" * len(MEASURES) + "}",
    r"\toprule",
    "Task & Part & Pairs & " + " & ".join(m[1] for m in MEASURES) + r" \\",
    r"\midrule",
  ]
  for r in out:
    cells = [
      f"{r[f'{k}_mean']:.{d}f} $\\pm$ {r[f'{k}_std']:.{d}f}" for k, _, _, d in MEASURES
    ]
    lines.append(
      f"{style.TASKS[r['task']].name} & {r['part']} & {r['pairs']} & "
      + " & ".join(cells)
      + r" \\"
    )
  lines += [
    r"\bottomrule",
    r"\end{tabular}",
    "% Mean +- std over the kept pairs. Offset: centroid of the segmented real part"
    " against the twin's mask, before and after the integer shift that maximizes their"
    " IoU (+-15 px). mm: the object on the table plane at its mid-height, the arm at"
    " the gripper center's depth from the camera, through the real camera's model.",
    "",
  ]
  tex = OUT / "table_measurement_pairs.tex"
  tex.write_text("\n".join(lines))
  return tex


def figure(rows: dict[str, list[dict]]) -> Path:
  from vbrl.analysis import plot_style as style

  plt = style.setup()
  figure, axes = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 5.5 * style.CM))
  panels = (
    (("iou", "IoU"), ("iou_aligned", "aligned"), "IoU with the twin"),
    (("offset_mm", "before"), ("offset_aligned_mm", "aligned"), "Offset (mm)"),
  )
  tasks = [t for t in TASKS if t in rows]
  for axis, (first, second, label), letter in zip(axes, panels, "ab", strict=True):
    positions, data, colors = [], [], []
    for i, task in enumerate(tasks):
      for j, part in enumerate(PARTS):
        for k, (key, _) in enumerate((first, second)):
          v = np.array([float(r[key]) for r in rows[task] if r["part"] == part])
          data.append(v[~np.isnan(v)])
          positions.append(i * 5 + j * 2.2 + k * 0.9)
          colors.append((OBJECT_COLOR if part == "object" else GRIPPER_COLOR, k))
    box = axis.boxplot(
      data,
      positions=positions,
      widths=0.75,
      showfliers=False,
      patch_artist=True,
      medianprops={"color": style.INK, "lw": 0},
      showmeans=True,
      meanprops={
        "marker": "o",
        "markersize": 3,
        "markerfacecolor": style.INK,
        "markeredgecolor": style.INK,
      },
    )
    for patch, (color, aligned) in zip(box["boxes"], colors, strict=True):
      patch.set_facecolor(color)
      patch.set_alpha(0.35 if aligned else 0.85)
      patch.set_edgecolor(color)
    axis.set_xticks([i * 5 + 1.55 for i in range(len(tasks))])
    axis.set_xticklabels([style.TASKS[t].name for t in tasks])
    axis.set_ylabel(label)
    style.hgrid(axis)
    style.clean_axes(axis)
    style.panel_label(axis, letter)
  from matplotlib.patches import Patch

  handles = [
    Patch(facecolor=OBJECT_COLOR, alpha=0.85, label="Object"),
    Patch(facecolor=GRIPPER_COLOR, alpha=0.85, label="Arm"),
    Patch(facecolor="#9a9a9a", alpha=0.35, label="After the best shift"),
  ]
  figure.legend(
    handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=style.TICK_SIZE
  )
  figure.tight_layout(rect=(0, 0.08, 1, 1))
  return style.save(figure, OUT / "fig_measurement_pairs.pdf")


def overlay(rows: dict[str, list[dict]]) -> tuple[Path, list[dict]]:
  # Per task the pair whose object IoU is closest to the task's mean.
  import cv2

  from vbrl.analysis import plot_style as style
  from vbrl.analysis.dataset import folder

  plt = style.setup()
  tasks = [t for t in TASKS if t in rows]
  figure, axes = plt.subplots(1, len(tasks), figsize=(style.FULL_WIDTH, 5.6 * style.CM))
  chosen = []
  for axis, task in zip(np.atleast_1d(axes), tasks, strict=True):
    objects = [r for r in rows[task] if r["part"] == "object" and r["iou"] != ""]
    ious = np.array([float(r["iou"]) for r in objects])
    keep = ~np.isnan(ious)
    mean = ious[keep].mean()
    pick = objects[int(np.nanargmin(np.where(keep, np.abs(ious - mean), np.nan)))]
    chosen.append(
      {
        "task": task,
        "pair": pick["pair"],
        "trial": pick["trial"],
        "step": pick["step"],
        "object_iou": float(pick["iou"]),
        "task_mean_iou": float(mean),
      }
    )
    k = int(pick["pair"])
    real = np.load(folder(task) / "real.npz")["obs_camera"][k].transpose(1, 2, 0)
    twin = np.load(folder(task) / "real_sim.npz")
    obj = twin["object_masks"][k]
    gripper = twin["masks"][k] & ~obj & ~twin["goal_masks"][k]
    scale = 4
    image = cv2.resize(real, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for mask, color in ((obj, OBJECT_COLOR), (gripper, GRIPPER_COLOR)):
      big = cv2.resize(
        mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
      )
      contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
      rgb = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
      cv2.drawContours(image, contours, -1, rgb, 2)
    axis.imshow(image)
    axis.set_axis_off()
    axis.set_title(
      f"{style.TASKS[task].name}\nobject IoU {float(pick['iou']):.2f}"
      f" (mean {mean:.2f})",
      fontsize=style.TICK_SIZE,
    )
  from matplotlib.lines import Line2D

  handles = [
    Line2D([], [], color=OBJECT_COLOR, lw=1.5, label="Twin object"),
    Line2D([], [], color=GRIPPER_COLOR, lw=1.5, label="Twin gripper"),
  ]
  figure.legend(
    handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=style.TICK_SIZE
  )
  figure.tight_layout(rect=(0, 0.07, 1, 1))
  return style.save(figure, OUT / "fig_measurement_overlay.pdf"), chosen


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import read_csv, write_csv

  parser = argparse.ArgumentParser(
    description="Real images against their twins: object and arm masks, kept pairs."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    print(build(task, args.force), flush=True)
  rows = {t: read_csv(path(t)) for t in TASKS if path(t).is_file()}
  print(table(rows))
  print(figure(rows))
  done, chosen = overlay(rows)
  write_csv(OUT / "fig_measurement_overlay.csv", chosen)
  print(done, json.dumps(chosen))


if __name__ == "__main__":
  main()


__all__ = ["PARTS", "build", "measure", "path", "summary"]
