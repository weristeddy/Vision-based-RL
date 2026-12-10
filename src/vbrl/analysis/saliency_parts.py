from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.dataset import folder
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS

OUT = RESULTS / "features" / "hirescam"
IMAGES = (("real_sim", "sim_twin"), ("real", "real"))
# mass_share: share of the map's mass on the part; top_share: share of the top pixels
# (as many as the mask has, as for the Jaccard) on the part; coverage: share of the
# part's pixels among the top pixels; area_share: the part's share of the image.
MEASURES = ("mass_share", "top_share", "coverage", "area_share")


def path(task: str) -> Path:
  return OUT / f"saliency_parts_{task}.csv"


def parts(task: str) -> dict[str, Any]:
  # The analysis mask split into its parts (the twin's, for twin and real frame).
  twin = np.load(folder(task) / "real_sim.npz")
  mask = twin["masks"].astype(bool)
  out = {"object": twin["object_masks"].astype(bool) & mask}
  if task != "lift_cube":
    out["goal"] = twin["goal_masks"].astype(bool) & mask & ~out["object"]
  out["gripper"] = mask & ~np.logical_or.reduce(list(out.values()))
  out["outside"] = ~mask
  return {"mask": mask, **out}


def top_pixels(maps: Any, mask: Any) -> Any:
  # As gradcam.jaccard: as many top pixels as the mask has.
  flat = maps.reshape(len(maps), -1)
  size = mask.reshape(len(maps), -1).sum(1)
  cut = np.array([np.partition(row, -n)[-n] for row, n in zip(flat, size, strict=True)])
  return flat >= cut[:, None]


def measures(flat: Any, top: Any, part: Any) -> dict[str, Any]:
  part = part.reshape(len(flat), -1)
  return {
    "mass_share": (flat * part).sum(1) / np.maximum(flat.sum(1), 1e-12),
    "top_share": (top & part).sum(1) / np.maximum(top.sum(1), 1),
    "coverage": (top & part).sum(1) / np.maximum(part.sum(1), 1),
    "area_share": part.mean(1),
  }


def rows(task: str) -> list[dict]:
  from vbrl.analysis.behavior import deployed
  from vbrl.analysis.stats import bootstrap_mean

  split = parts(task)
  mask = split.pop("mask")
  trials = np.load(folder(task) / "real.npz")["trial"].astype(str)
  out = []
  for variant in deployed(task):
    stored = np.load(ANALYSIS / task / "hirescam" / f"{variant}.npz")
    for key, image in IMAGES:
      maps = stored[key].astype(np.float32)
      flat, top = maps.reshape(len(maps), -1), top_pixels(maps, mask)
      for part, region in split.items():
        for measure, values in measures(flat, top, region).items():
          mean, low, high = bootstrap_mean(values, trials)
          out.append(
            {
              "task": task,
              "variant": variant,
              "image": image,
              "part": part,
              "measure": measure,
              "mean": mean,
              "ci_low": low,
              "ci_high": high,
              "pairs": len(values),
              "mask_pixels": float(mask.sum((1, 2)).mean()),
              "interval": "bootstrap 95% percentile CI over trials, 1000 resamples",
            }
          )
    print(f"{task} {variant}: done", flush=True)
  return out


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import write_csv

  parser = argparse.ArgumentParser(
    description="Where the HiResCAM maps fall: gripper, object, goal, outside."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    if path(task).is_file() and not args.force:
      continue
    print(write_csv(path(task), rows(task)))


if __name__ == "__main__":
  main()


__all__ = ["MEASURES", "measures", "parts", "path", "rows", "top_pixels"]
