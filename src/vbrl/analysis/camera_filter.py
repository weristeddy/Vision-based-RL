from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import colors
from vbrl.analysis.action_gap import _actions, _groups
from vbrl.analysis.behavior import deployed, write_csv
from vbrl.analysis.dataset import folder, probe_states, probe_targets
from vbrl.analysis.feature_analysis import (
  ANALYSIS,
  _read,
  features,
  load_student,
  state_partners,
)
from vbrl.analysis.feature_summary import CI, _paired_ratio
from vbrl.analysis.mechanism import OUT, dilate
from vbrl.analysis.probes import TARGETS, errors, fit, split
from vbrl.analysis.stats import bootstrap_mean

TASK = "push_chain"
REFERENCE = "push_t"
TARGET = "chain_world"
# Rows above this show the rig's back wall, not the table.
TABLE_ROW = 70
MARGIN_PX = 6
MEASURES = (
  "position_error_mm",
  "yaw_error_deg",
  "hinge_1_error_deg",
  "hinge_2_error_deg",
)


def _linear(x: Any) -> Any:
  x = np.asarray(x, dtype=float) / 255.0
  return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x: Any) -> Any:
  x = np.clip(x, 0, 1)
  y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
  return np.round(255 * y).astype(np.uint8)


def table_mean(real: dict, twin: dict) -> Any:
  # Mean linear RGB of the table: outside the twin's arm, object and goal masks.
  keep = ~dilate(
    twin["robot_masks"] | twin["object_masks"] | twin["goal_masks"], MARGIN_PX
  )
  keep[:, :TABLE_ROW] = False
  total, count = np.zeros(3), 0
  for image, mask in zip(real["obs_camera"], keep, strict=True):
    pixels = _linear(image.transpose(1, 2, 0)[mask])
    total, count = total + pixels.sum(0), count + len(pixels)
  return total / count


def gains() -> Any:
  # White balance and exposure: one gain per channel in linear RGB that gives the
  # chain recordings' table the Push-T recordings' table color.
  data = {
    task: {name: np.load(folder(task) / f"{name}.npz") for name in ("real", "real_sim")}
    for task in (TASK, REFERENCE)
  }
  return table_mean(data[REFERENCE]["real"], data[REFERENCE]["real_sim"]) / table_mean(
    data[TASK]["real"], data[TASK]["real_sim"]
  )


def filtered(images: Any, gain: Any) -> Any:
  return np.stack(
    [
      _srgb(_linear(image.transpose(1, 2, 0)) * gain).transpose(2, 0, 1)
      for image in images
    ]
  )


def color_rows(real: dict, images: dict[str, Any]) -> list[dict]:
  from vbrl.rig.measure import view_for

  training = [
    r for r in _read(OUT / f"colors_{TASK}.csv.gz") if r["source"] == "training"
  ]
  rows = []
  for name, frames in images.items():
    view = view_for(frames[0].transpose(1, 2, 0))
    values: dict[str, list] = {"object": [], "goal": []}
    for k, chw in enumerate(frames):
      image = chw.transpose(1, 2, 0)
      seen = colors._real_segmentation(TASK, view, image)
      for part, mask in colors._parts(real, k).items():
        value = colors._hsv(image, mask & seen[part])
        if value is not None:
          values[part].append(value)
    for part, v in values.items():
      for i, channel in ((1, "saturation"), (2, "value")):
        mean = float(np.mean([x[i] for x in v]))
        reference = np.array([float(r[channel]) for r in training if r["part"] == part])
        rows.append(
          {
            "image": name,
            "part": part,
            "channel": channel,
            "mean": mean,
            "training_percentile": 100 * float((reference < mean).mean()),
          }
        )
  return rows


def measure_rows(real: dict, twin: dict, image: Any) -> list[dict]:
  states = dict(np.load(folder(TASK) / "states.npz"))
  test = split(states["episode"])
  spec = TARGETS[TASK][TARGET]
  train = probe_targets(TASK, probe_states(TASK, "train"))[TARGET]
  truth = probe_targets(TASK, probe_states(TASK, "real"))[TARGET]
  trials = real["trial"].astype(str)
  partner = state_partners(trials)
  corrected = {**real, "obs_camera": image}
  rows = []
  for variant, run in deployed(TASK).items():
    cached = dict(np.load(ANALYSIS / TASK / "features" / f"{variant}.npz"))
    model = load_student(TASK, variant, run)
    predict, _ = fit(
      "linear", spec, cached["train"][~test], train[~test], states["episode"][~test]
    )
    feats = {
      "twin": cached["real_sim"],
      "original": cached["real"],
      "filtered": features(model, image),
    }
    groups = _groups(twin)
    on_twin = _actions(model, twin, groups)
    spread = np.linalg.norm(on_twin - on_twin[partner], axis=1)
    acts = {"original": _actions(model, real, groups)}
    acts["filtered"] = _actions(model, corrected, groups)
    for name, f in feats.items():
      err = errors(spec, predict(f), truth)
      for key in MEASURES:
        mean, low, high = bootstrap_mean(err[key], trials)
        rows.append(
          {
            "variant": variant,
            "image": name,
            "measure": key,
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
          }
        )
      if name in acts:
        gap = np.linalg.norm(acts[name] - on_twin, axis=1)
        mean, low, high = _paired_ratio(gap, spread, trials)
        rows.append(
          {
            "variant": variant,
            "image": name,
            "measure": "action_gap",
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
          }
        )
    print(f"{variant}: done", flush=True)
  return [{**r, "interval": CI} for r in rows]


def paths() -> dict[str, Any]:
  return {
    "measures": OUT / f"camera_filter_{TASK}.csv",
    "colors": OUT / f"camera_filter_colors_{TASK}.csv",
  }


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Chain recordings corrected to the Push-T recordings' camera colors."
  ).parse_args(argv)
  real = dict(np.load(folder(TASK) / "real.npz"))
  twin = dict(np.load(folder(TASK) / "real_sim.npz"))
  gain = gains()
  image = filtered(real["obs_camera"], gain)
  path = paths()
  colour = color_rows(real, {"original": real["obs_camera"], "filtered": image})
  colour += [
    {"image": "filtered", "part": "gain", "channel": c, "mean": float(g)}
    for c, g in zip("RGB", gain, strict=True)
  ]
  print(write_csv(path["colors"], colour))
  print(write_csv(path["measures"], measure_rows(real, twin, image)))


if __name__ == "__main__":
  main()


__all__ = ["filtered", "gains", "paths"]
