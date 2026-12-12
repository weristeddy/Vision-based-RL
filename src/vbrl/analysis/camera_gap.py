from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis.behavior import deployed, write_csv
from vbrl.analysis.dataset import (
  REFERENCE,
  folder,
  probe_states,
  probe_targets,
  render_set,
)
from vbrl.analysis.distance import cosine_distance
from vbrl.analysis.feature_analysis import (
  features,
  load_student,
  state_partners,
)
from vbrl.analysis.pairs import States
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS
from vbrl.analysis.probes import TARGETS, errors, fit, main_target
from vbrl.analysis.stats import bootstrap_mean


def fixed_twins(task: str, rig: bool) -> Any:
  # The pairs' twins with one fixed appearance (no light, colour or texture draws),
  # once with the policy's training camera on the flat table and once with the rig
  # geometry: the two differ only in camera intrinsics and table plane.
  name = "rig" if rig else "sim_camera"
  path = folder(task) / f"real_sim_{name}_fixed.npz"
  real = np.load(folder(task) / "real.npz")
  if not path.is_file() or len(np.load(path)["obs_camera"]) != len(real["trial"]):
    states = States(real["joints"], real["objects"], real["goals"])
    rendered = render_set(
      task, REFERENCE, states, keep_masks=False, rig=rig, fixed_appearance=True
    )
    np.savez_compressed(path, obs_camera=rendered["obs_camera"])
  return np.load(path)["obs_camera"]


def gap(task: str) -> list[dict]:
  data = {n: np.load(folder(task) / f"{n}.npz") for n in ("train", "real", "real_sim")}
  sim_camera, rig = fixed_twins(task, False), fixed_twins(task, True)
  trials = data["real"]["trial"].astype(str)
  partner = state_partners(trials)
  spec = TARGETS[task][main_target(task)]
  truth = probe_targets(task, probe_states(task, "real"))[main_target(task)]
  train = probe_targets(task, probe_states(task, "train"))[main_target(task)]
  episodes = np.load(folder(task) / "states.npz")["episode"]
  pixel = np.abs(rig.astype(np.float32) - sim_camera.astype(np.float32)).mean((1, 2, 3))
  rows = []
  for variant, run in deployed(task).items():
    cache = ANALYSIS / task / "features" / f"{variant}.npz"
    cached = dict(np.load(cache))
    model = load_student(task, variant, run)
    feats = {
      "train": cached["train"],
      "twin": cached["real_sim"],
      "real": cached["real"],
      "sim_camera": features(model, sim_camera),
      "rig": features(model, rig),
    }
    predict, _ = fit("linear", spec, feats["train"], train, episodes)
    d_state = cosine_distance(feats["twin"], feats["twin"][partner]).mean()
    measures = {
      "D_camera": cosine_distance(feats["sim_camera"], feats["rig"]),
      "D_real": cosine_distance(feats["real"], feats["twin"]),
      "pixel_difference": pixel,
    }
    for name in ("sim_camera", "rig", "twin", "real"):
      measures[f"probe_error_mm_{name}"] = errors(spec, predict(feats[name]), truth)[
        "position_error_mm"
      ]
    for name, values in measures.items():
      mean, low, high = bootstrap_mean(values, trials)
      row = {
        "task": task,
        "variant": variant,
        "measure": name,
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
      }
      if name.startswith("D_"):
        row["relative_to_D_state"] = mean / d_state
      rows.append(row)
    print(f"{task} {variant}: done", flush=True)
  return rows


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Twins with the training camera against the rig camera."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    path = RESULTS / "features" / "distance" / f"camera_gap_{task}.csv"
    print(write_csv(path, gap(task)))


if __name__ == "__main__":
  main()


__all__ = ["fixed_twins", "gap"]
