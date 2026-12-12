from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis.behavior import deployed, write_csv
from vbrl.analysis.dataset import (
  REFERENCE,
  TRAINING,
  folder,
  probe_states,
  probe_targets,
  render_set,
)
from vbrl.analysis.feature_analysis import features, load_student
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS
from vbrl.analysis.probes import TARGETS, errors, fit, main_target, split
from vbrl.analysis.stats import bootstrap_mean

# Why are twins harder than held-out episodes? Swap one factor at a time:
# held-out states in the twins' scene, and the pairs' states in the training scene.
SWAPS = {
  "held_out_in_reference": ("train", REFERENCE),
  "pairs_in_training": ("real", TRAINING),
}


def renders(task: str) -> dict[str, Any]:
  states = np.load(folder(task) / "states.npz")
  test = split(states["episode"])
  out = {}
  for name, (which, scene) in SWAPS.items():
    path = folder(task) / f"shift_{name}.npz"
    chosen = probe_states(task, which)
    if which == "train":
      chosen = chosen.take(np.flatnonzero(test))
    if not path.is_file() or len(np.load(path)["obs_camera"]) != len(chosen):
      rendered = render_set(task, scene, chosen, keep_masks=False, rig=True)
      np.savez_compressed(path, obs_camera=rendered["obs_camera"])
    out[name] = (np.load(path)["obs_camera"], chosen)
  return out


def shift(task: str) -> list[dict]:
  states = np.load(folder(task) / "states.npz")
  test = split(states["episode"])
  groups = {
    "held_out_in_reference": states["episode"][test],
    "pairs_in_training": np.load(folder(task) / "real.npz")["trial"].astype(str),
  }
  target = main_target(task)
  spec = TARGETS[task][target]
  train = probe_targets(task, probe_states(task, "train"))[target]
  images = renders(task)
  rows = []
  for variant, run in deployed(task).items():
    cached = np.load(ANALYSIS / task / "features" / f"{variant}.npz")
    predict, _ = fit(
      "linear", spec, cached["train"][~test], train[~test], states["episode"][~test]
    )
    model = load_student(task, variant, run)
    for name, (pixels, chosen) in images.items():
      truth = probe_targets(task, chosen)[target]
      error = errors(spec, predict(features(model, pixels)), truth)
      values = error["position_error_mm"]
      mean, low, high = bootstrap_mean(values, groups[name])
      rows.append(
        {
          "task": task,
          "variant": variant,
          "target": target,
          "set": name,
          "measure": "position_error_mm",
          "mean": mean,
          "ci_low": low,
          "ci_high": high,
          "median": float(np.median(values)),
          "images": len(values),
        }
      )
    print(f"{task} {variant}: done", flush=True)
  return rows


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Scene against state shift.")
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    path = RESULTS / "features" / "probes" / f"probe_shift_{task}.csv"
    print(write_csv(path, shift(task)))


if __name__ == "__main__":
  main()


__all__ = ["shift"]
