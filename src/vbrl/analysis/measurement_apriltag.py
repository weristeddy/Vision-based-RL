from __future__ import annotations

import argparse
import dataclasses
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.measurement_benchmark import OUT
from vbrl.analysis.plot_style import ANALYSIS

# Taken 2026-09-15 at 1280 x 720; removed from the repo in 41337dd. The goal was a
# filled T of tape then, with the tags printed on paper beside its stem.
COMMIT = "c833dab"
GOALS = (2, 3, 4)
IMAGES = ANALYSIS.parent / "measurement" / "apriltags"
# As c833dab:src/vbrl/deployment/goal_pose.py: the detector's 31 mm black square, the
# 7 mm white margin against the crossbar, the crossbar's inner edge at y = -10.7 mm.
TAG_BLACK_M = 0.031
MARGIN_M = 0.007
CROSSBAR_INNER_EDGE_M = -0.0107
TAG_LEFT, TAG_RIGHT = 0, 1
# Goal 2's sheets lie swapped: it shows the T the same way up as goal 3 with the ids
# in reverse order, which put its tag pose 180 deg and 23 mm (twice the stem offset)
# out; c833dab kept that pose as goal2_swapped.png.
SWAPPED = (2,)


def image(goal: int) -> Any:
  from vbrl.rig.measure import read

  path = IMAGES / f"goal{goal}_1280x720.png"
  if not path.is_file():
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = subprocess.run(
      ["git", "show", f"{COMMIT}:artifacts/deployment/apriltags/{path.name}"],
      capture_output=True,
      check=True,
    ).stdout
    path.write_bytes(blob)
  return read(path)


def tags(picture: Any) -> dict[int, Any]:
  import cv2

  detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9),
    cv2.aruco.DetectorParameters(),
  )
  corners, ids, _ = detector.detectMarkers(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY))
  return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=True)}


def tag_pose(view: Any, found: dict, swapped: bool) -> tuple[float, float, float]:
  # goal_pose.solve_goal_pose: both tag centers onto the table, yaw along the
  # baseline, the origin one scalar along the stem from the midpoint.
  order = (TAG_RIGHT, TAG_LEFT) if swapped else (TAG_LEFT, TAG_RIGHT)
  left, right = (view.on_table(found[t].mean(0))[:2] for t in order)
  dx, dy = right - left
  yaw = math.atan2(dy, dx)
  offset = -(CROSSBAR_INNER_EDGE_M + MARGIN_M + TAG_BLACK_M / 2.0)
  x, y = (left + right) / 2.0 + offset * np.array([-math.sin(yaw), math.cos(yaw)])
  return float(x), float(y), yaw


def plane_check(view: Any, found: dict) -> dict[str, float]:
  # Each tag's own pose (31 mm square) against the calibrated plane, and the
  # square's side as the calibrated plane sees it.
  import cv2

  h = TAG_BLACK_M / 2
  square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
  heights, tilts, sides = [], [], []
  for corners in found.values():
    _, rvec, tvec = cv2.solvePnP(
      square, corners, view.matrix, view.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    rotation = cv2.Rodrigues(rvec)[0]
    points = (rotation @ square.T).T + tvec.ravel()
    base = (view.pose[:3, :3] @ points.T).T + view.pose[:3, 3]
    heights.append(np.mean(base[:, 2] - view.table_z(base[:, 0], base[:, 1])))
    normal = view.pose[:3, :3] @ rotation[:, 2]
    tilts.append(math.degrees(math.acos(abs(normal[2]))))
    flat = np.array([view.on_table(c) for c in corners])
    sides.append(np.linalg.norm(np.roll(flat, -1, 0) - flat, axis=1).mean())
  return {
    "pnp_height_mm": 1000 * float(np.mean(heights)),
    "pnp_tilt_deg": float(np.median(tilts)),
    "side_on_plane_mm": 1000 * float(np.mean(sides)),
  }


def filled_fit(view: Any, picture: Any) -> Any:
  # rig.measure.measure_goal with the filled tape region in place of its hole: the
  # same chromaticity mask, footprint model, free tape offset and search.
  from vbrl.rig.measure import (
    CHROMATICITY_MARGIN,
    MIN_INTENSITY,
    WORKSPACE,
    _fill,
    _fit,
    _largest_region,
    _placed,
    _rectangle,
    render_goal,
  )

  rgb = picture.astype(np.float32)
  intensity = rgb.sum(axis=-1)
  workspace = np.zeros((view.height, view.width), np.uint8)
  _fill(workspace, view.project(_placed(view, _rectangle(*WORKSPACE), (0, 0, 0), 0.0)))
  green = rgb[..., 1] / np.maximum(intensity, 1.0)
  valid = (workspace > 0) & (intensity > MIN_INTENSITY)
  green -= np.median(green[valid])
  tape = _largest_region(((green > CHROMATICITY_MARGIN) & valid).astype(np.uint8))
  return _fit(view, "push_t", tape, render_goal, 0.0, (0.0,), 3)


def lowered(view: Any, millimetres: float) -> Any:
  c, a, b = view.table
  return dataclasses.replace(view, table=(c - millimetres / 1000, a, b))


def compare(view: Any, plane: str) -> list[dict]:
  rows = []
  for goal in GOALS:
    picture = image(goal)
    found = tags(picture)
    reference = tag_pose(view, found, goal in SWAPPED)
    fit = filled_fit(view, picture)
    x, y, yaw, slack = fit.pose
    rows.append(
      {
        "plane": plane,
        "goal": goal,
        "tags_swapped": goal in SWAPPED,
        "tag_x": reference[0],
        "tag_y": reference[1],
        "tag_yaw": reference[2],
        "fit_x": x,
        "fit_y": y,
        "fit_yaw": yaw,
        "fit_iou": fit.iou,
        "fit_reliable": fit.reliable,
        "fit_tape_offset_mm": 1000 * slack,
        "position_mm": 1000 * math.hypot(x - reference[0], y - reference[1]),
        "dx_mm": 1000 * (x - reference[0]),
        "dy_mm": 1000 * (y - reference[1]),
        "yaw_deg": math.degrees(math.remainder(yaw - reference[2], 2 * math.pi)),
        **plane_check(view, found),
      }
    )
  return rows


def table(rows: list[dict]) -> Path:
  from vbrl.analysis.behavior import write_csv

  write_csv(OUT / "table_measurement_apriltag.csv", rows)
  lines = [
    r"\begin{tabular}{llcccc}",
    r"\toprule",
    r"Plane & Goal & Position (mm) & Yaw ($^\circ$) & Fit IoU & Tape offset (mm) \\",
    r"\midrule",
  ]
  for plane in dict.fromkeys(r["plane"] for r in rows):
    mine = [r for r in rows if r["plane"] == plane]
    for r in mine:
      lines.append(
        f"{plane} & {r['goal']} & {r['position_mm']:.2f} & {r['yaw_deg']:+.2f} & "
        f"{r['fit_iou']:.3f} & {r['fit_tape_offset_mm']:+.2f} \\\\"
      )
    position = np.array([r["position_mm"] for r in mine])
    yaw = np.abs([r["yaw_deg"] for r in mine])
    lines.append(
      f"{plane} & mean $\\pm$ std & {position.mean():.2f} $\\pm$ "
      f"{position.std(ddof=1):.2f} & {yaw.mean():.2f} $\\pm$ {yaw.std(ddof=1):.2f}"
      r" & & \\"
    )
    lines.append(r"\midrule")
  lines[-1] = r"\bottomrule"
  lines += [
    r"\end{tabular}",
    "% The goal pose from the two AprilTags (as goal_pose.py, c833dab) against the"
    " rig fit of the filled taped T (measure_goal's method on the filled region),"
    " 1280 x 720, current calibration; yaw signed, its mean over absolute values."
    " Lowered: the table plane moved to the height the tags' own poses give.",
    "",
  ]
  tex = OUT / "table_measurement_apriltag.tex"
  tex.write_text("\n".join(lines))
  return tex


def main(argv: Any = None) -> None:
  from vbrl.rig.view import ExternalView

  argparse.ArgumentParser(
    description="AprilTag goal against the rig fit of the filled taped T."
  ).parse_args(argv)
  view = ExternalView.load(1280, 720)
  rows = compare(view, "calibrated")
  drop = -float(np.mean([r["pnp_height_mm"] for r in rows]))
  rows += compare(lowered(view, drop), f"lowered {drop:.1f} mm")
  for r in rows:
    print(
      f"{r['plane']:>18} goal{r['goal']} position {r['position_mm']:.2f} mm "
      f"(dx {r['dx_mm']:+.2f}, dy {r['dy_mm']:+.2f}) yaw {r['yaw_deg']:+.2f} deg "
      f"IoU {r['fit_iou']:.3f} tape {r['fit_tape_offset_mm']:+.2f} mm "
      f"tag height {r['pnp_height_mm']:+.1f} mm side {r['side_on_plane_mm']:.2f} mm"
    )
  print(table(rows))


if __name__ == "__main__":
  main()


__all__ = ["compare", "filled_fit", "tag_pose", "tags"]
