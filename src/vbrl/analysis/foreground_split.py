from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.distance import cosine_distance
from vbrl.analysis.feature_analysis import load_student, state_partners
from vbrl.analysis.mechanism import (
  COMPOSITE_SEED,
  COMPOSITES_SHOWN,
  DILATION_PX,
  OUT,
  _features,
  _fingerprint,
  _ratio_row,
  _row,
  composite,
  dilate,
  foreground,
)
from vbrl.analysis.plot_style import ANALYSIS, TASKS

# The real arm's cables hang beside it and the render has none: pixels within this
# band around the twin's arm that are dark in the real frame and not in the twin.
CABLE_BAND_PX = 20
# Darker than this fraction of the band's median brightness; cast shadows on the
# table stay above it, the black cables and arm below.
CABLE_DARK = 0.35
# The twin shows table there: brighter than this fraction of the band's median, which
# leaves out the dark space behind the table and the twin's own shadows.
TWIN_TABLE = 0.6
PARTS = ("arm", "cables", "arm_cables", "object_goal", "all")
COLORS = {"arm": (255, 0, 255), "cables": (0, 255, 255), "object_goal": (255, 220, 0)}


def _gray(images: Any) -> Any:
  return images.astype(np.float32).mean(1)


def cable_masks(real: Any, twin: Any, arm: Any, others: Any) -> Any:
  band = dilate(arm, CABLE_BAND_PX) & ~arm & ~others
  out = np.zeros_like(band)
  gray_real, gray_twin = _gray(real), _gray(twin)
  for k in range(len(band)):
    if not band[k].any():
      continue
    real_ref = np.median(gray_real[k][band[k]])
    twin_ref = np.median(gray_twin[k][band[k]])
    out[k] = (
      band[k]
      & (gray_real[k] < CABLE_DARK * real_ref)
      & (gray_twin[k] >= TWIN_TABLE * twin_ref)
    )
  return out


def masks(data: dict) -> dict[str, Any]:
  twin = data["real_sim"]
  arm = foreground(twin, keys=("robot_masks",))
  object_goal = foreground(twin, keys=("object_masks", "goal_masks"))
  cables = cable_masks(data["real"]["obs_camera"], twin["obs_camera"], arm, object_goal)
  return {
    "arm": arm,
    "cables": cables,
    "arm_cables": arm | cables,
    "object_goal": object_goal & ~arm,
    "all": arm | cables | object_goal,
  }


def cached(task: str, variant: str, run: str, data: dict, parts: dict) -> dict:
  path = ANALYSIS / task / "mechanism" / f"{variant}_split.npz"
  stamp = (
    f"{_fingerprint(data)}-{DILATION_PX}-{CABLE_BAND_PX}-{CABLE_DARK}-{TWIN_TABLE}"
  )
  if path.is_file():
    stored = dict(np.load(path))
    if str(stored["run"]) == run and str(stored["images"]) == stamp:
      return stored
  model = load_student(task, variant, run)
  real, twin = data["real"]["obs_camera"], data["real_sim"]["obs_camera"]
  out = {"real": _features(model, real), "twin": _features(model, twin)}
  for name, mask in parts.items():
    out[name] = _features(model, composite(real, twin, mask))
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, run=run, images=stamp, **out)
  return out


def split_rows(
  task: str, variant: str, feats: dict, parts: dict, trials: Any
) -> list[dict]:
  real, twin = feats["real"], feats["twin"]
  d_real = cosine_distance(real, twin)
  d_state = cosine_distance(twin, twin[state_partners(trials)])
  rows = [
    {"part": "none", **_row(task, variant, "D_state", d_state, trials)},
    {"part": "none", **_row(task, variant, "D_real", d_real, trials)},
  ]
  for name, mask in parts.items():
    # Only this part of the real frame pasted onto the twin.
    shift = cosine_distance(feats[name], twin)
    pixels = float(mask.mean())
    for row in (
      _row(task, variant, "D_part", shift, trials),
      _ratio_row(task, variant, "D_part / D_real", shift, d_real, trials),
      _ratio_row(task, variant, "D_part / D_state", shift, d_state, trials),
    ):
      rows.append({"part": name, **row, "image_fraction": pixels})
  return rows


def sheet(task: str, data: dict, parts: dict) -> Path:
  from PIL import Image

  real, twin = data["real"]["obs_camera"], data["real_sim"]["obs_camera"]
  rng = np.random.default_rng(COMPOSITE_SEED)
  pick = np.sort(rng.choice(len(real), min(COMPOSITES_SHOWN, len(real)), False))
  rows = []
  for k in pick:
    painted = real[k].copy()
    for name, color in COLORS.items():
      painted[:, parts[name][k]] = (
        painted[:, parts[name][k]] // 2 + np.array(color)[:, None] // 2
      )
    tiles = [real[k], twin[k], painted]
    tiles += [np.where(parts[n][k][None], real[k], twin[k]) for n in PARTS[:4]]
    rows.append(np.concatenate(tiles, 2).transpose(1, 2, 0))
  path = OUT / f"split_composites_{task}.png"
  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(np.concatenate(rows, 0)).save(path)
  return path


def analyse(task: str, force: bool) -> list[Path]:
  from vbrl.analysis.behavior import deployed

  path = OUT / f"split_{task}.csv"
  if path.is_file() and not force:
    return []
  root = folder(task)
  data = {name: dict(np.load(root / f"{name}.npz")) for name in ("real", "real_sim")}
  parts = masks(data)
  trials = data["real"]["trial"].astype(str)
  rows = []
  for variant, run in deployed(task).items():
    feats = cached(task, variant, run, data, parts)
    rows += split_rows(task, variant, feats, parts, trials)
    print(f"{task} {variant}: done", flush=True)
  for row in rows:
    row["dilation_px"] = DILATION_PX
    row["cable_band_px"] = CABLE_BAND_PX
    row["cable_dark"] = CABLE_DARK
    row["twin_table"] = TWIN_TABLE
  return [write_csv(path, rows), sheet(task, data, parts)]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Which part of the real foreground shifts the features."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  parser.add_argument(
    "--sheet-only", action="store_true", help="only the mask sheet, no features"
  )
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    if args.sheet_only:
      root = folder(task)
      data = {n: dict(np.load(root / f"{n}.npz")) for n in ("real", "real_sim")}
      print(sheet(task, data, masks(data)))
      continue
    for path in analyse(task, args.force):
      print(path)


if __name__ == "__main__":
  main()


__all__ = ["CABLE_BAND_PX", "CABLE_DARK", "analyse", "cable_masks", "masks"]
