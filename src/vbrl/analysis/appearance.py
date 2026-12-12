from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.alignment import ARM_SEGMENTATION
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.distance import cosine_distance
from vbrl.analysis.mechanism import (
  DILATION_PX,
  OUT,
  _fingerprint,
  _ratio_row,
  _row,
  condition_features,
  dilate,
  reference,
)
from vbrl.analysis.plot_style import TASKS

# (part, change, amounts): brightness and saturation as factors, hue in degrees,
# gamma as the exponent on 0-1 intensities.
CHANGES = (
  ("arm", "brightness", (0.8, 0.9, 1.1, 1.2)),
  ("object", "brightness", (0.8, 0.9, 1.1, 1.2)),
  ("object", "hue", (-10.0, -5.0, 5.0, 10.0)),
  ("arm", "hue", (-10.0, -5.0, 5.0, 10.0)),
  ("object", "saturation", (0.8, 1.2)),
  ("arm", "saturation", (0.8, 1.2)),
  ("arm", "gamma", (0.8, 1.25)),
)


def name(part: str, change: str, amount: float) -> str:
  return f"{part}_{change}_{amount:g}"


def change(images: Any, mask: Any, kind: str, amount: float) -> Any:
  import cv2

  out = images.copy()
  for k in range(len(images)):
    if not mask[k].any():
      continue
    rgb = images[k].transpose(1, 2, 0).astype(np.float32) / 255.0
    if kind == "brightness":
      edited = rgb * amount
    elif kind == "gamma":
      edited = rgb**amount
    else:
      hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
      if kind == "hue":
        hsv[..., 0] = (hsv[..., 0] + amount) % 360.0
      else:
        hsv[..., 1] = np.clip(hsv[..., 1] * amount, 0.0, 1.0)
      edited = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    edited = np.clip(np.round(edited * 255.0), 0, 255).astype(np.uint8)
    out[k][:, mask[k]] = edited.transpose(2, 0, 1)[:, mask[k]]
  return out


def matched(images: Any, mask: Any, part: str, gap: list[dict]) -> Any:
  import cv2

  # Each twin's part moved to the real part's mean color, measured per pair
  # (alignment.measure): the object by ratios and hue, the nearly black arm by
  # differences.
  out = images.copy()
  for k in range(len(images)):
    g = gap[k]
    if not mask[k].any() or not np.isfinite(g[f"{part}_value_ratio"]):
      continue
    rgb = images[k].transpose(1, 2, 0).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if part == "object":
      hsv[..., 0] = (hsv[..., 0] + g["object_hue_difference_deg"]) % 360.0
      hsv[..., 1] *= g["object_saturation_ratio"]
      hsv[..., 2] *= g["object_value_ratio"]
    else:
      hsv[..., 1] += g["arm_saturation_difference"]
      hsv[..., 2] += g["arm_value_difference"]
    hsv[..., 1:] = np.clip(hsv[..., 1:], 0.0, 1.0)
    edited = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    edited = np.clip(np.round(edited * 255.0), 0, 255).astype(np.uint8)
    out[k][:, mask[k]] = edited.transpose(2, 0, 1)[:, mask[k]]
  return out


def gaps(task: str) -> list[dict]:
  from vbrl.analysis.feature_analysis import _read

  path = OUT / f"offsets_pairs_{task}.csv.gz"
  if not path.is_file():
    raise FileNotFoundError(f"{path}: run vbrl.analysis.alignment first.")
  return [
    {k: v if k == "trial" else float(v) for k, v in r.items()} for r in _read(path)
  ]


def parts(data: dict) -> dict[str, Any]:
  masks = data["real_sim"]
  arm = dilate(masks["robot_masks"], DILATION_PX)
  return {"arm": arm, "object": dilate(masks["object_masks"], DILATION_PX) & ~arm}


def makers(data: dict, gap: list[dict]) -> dict[str, Any]:
  twin, regions = data["real_sim"]["obs_camera"], parts(data)
  out = {
    name(part, kind, amount): (
      lambda p=part, k=kind, a=amount: change(twin, regions[p], k, a)
    )
    for part, kind, amounts in CHANGES
    for amount in amounts
  }
  for part in ("arm", "object"):
    out[f"{part}_matched"] = lambda p=part: matched(twin, regions[p], p, gap)
  return out


def rows(task: str, feats: dict, refs: dict) -> list[dict]:
  trials = np.load(folder(task) / "real.npz")["trial"].astype(str)
  out = []
  for variant, f in feats.items():
    ref = refs[variant]
    base = {"part": "", "change": "real image", "amount": ""}
    out += [
      {**base, **row}
      for row in (
        _row(task, variant, "D", ref["d_real"], trials),
        _ratio_row(task, variant, "D / D_state", ref["d_real"], ref["d_state"], trials),
      )
    ]
    changes = [
      (part, kind, amount, name(part, kind, amount))
      for part, kind, amounts in CHANGES
      for amount in amounts
    ]
    changes += [(p, "real mean color", "", f"{p}_matched") for p in ("arm", "object")]
    for part, kind, amount, key in changes:
      d = cosine_distance(ref["twin"], f[key])
      base = {"part": part, "change": kind, "amount": amount}
      out += [
        {**base, **row}
        for row in (
          _row(task, variant, "D", d, trials),
          _ratio_row(task, variant, "D / D_state", d, ref["d_state"], trials),
        )
      ]
  return out


def analyse(task: str, force: bool) -> list[Path]:
  path = OUT / f"appearance_{task}.csv"
  if path.is_file() and not force:
    return []
  root = folder(task)
  data = {n: dict(np.load(root / f"{n}.npz")) for n in ("real", "real_sim")}
  stamp = f"{_fingerprint(data)}-{DILATION_PX}-{ARM_SEGMENTATION}"
  feats = condition_features(task, "appearance", stamp, makers(data, gaps(task)), force)
  return [write_csv(path, rows(task, feats, reference(task)))]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="The features' reaction to appearance changes of arm and object."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    for path in analyse(task, args.force):
      print(path)


if __name__ == "__main__":
  main()


__all__ = ["CHANGES", "analyse", "change"]
