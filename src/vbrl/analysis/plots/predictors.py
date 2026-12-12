from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import HELD_OUT, OUTCOME, mean_std, output, seeds, sim
from vbrl.analysis.plots.features_common import (
  MAIN_MEASURE,
  pick,
  real_outcome,
  summary,
)
from vbrl.analysis.probes import TARGETS, main_target

OUTPUT = output("prediction", "predictors")
SIM_SCENES = ("training", "wood049")


SIM_ALL = (*SIM_SCENES, *HELD_OUT["push_t"])
PROBE_SETS = {
  "probe_error_sim_test_mm": ("sim_test", MAIN_MEASURE),
  "probe_error_sim_twin_mm": ("sim_twin", MAIN_MEASURE),
  "probe_error_real_mm": ("real", MAIN_MEASURE),
  "probe_error_ratio_real_twin": ("real / sim_twin", "position_error_ratio"),
}
DISTANCES = ("D_real", "D_state", "r_real")
JACCARD = {"jaccard_sim_twin": "sim_twin", "jaccard_real": "real"}
ACTIONS = {
  "action_gap": "action_gap",
  "action_real_twin": "real_twin",
  "action_twin_teacher": "twin_teacher",
}


def _actions(task: str) -> list[dict]:
  from vbrl.analysis.action_gap import paths
  from vbrl.analysis.behavior import read_csv

  path = paths(task)["summary"]
  return read_csv(path) if path.is_file() else []


def _deployed(values: list[dict], variant: str, scene: str, metric: str) -> Any:
  found = [
    float(r["value"])
    for r in values
    if (r["variant"], r["scene"], r["metric"]) == (variant, scene, metric)
    and r["deployed"] == "True"
  ]
  return 100 * found[0] if found else ""


def _mean(row: dict | None) -> Any:
  return float(row["mean"]) if row else ""


def rows(task: str) -> list[dict]:
  values = sim(task) if task in OUTCOME else []
  probes, distance = summary(task, "probes"), summary(task, "distance")
  jaccard, outcome = summary(task, "jaccard"), real_outcome(task)
  actions = _actions(task)
  target = main_target(task) if task in TARGETS else ""
  present = {r["variant"] for r in values} | set(outcome)
  out = []
  for variant in style.variants_for(present, appendix=True):
    row: dict[str, Any] = {
      "task": task,
      "variant": variant,
      "appendix_only": style.VARIANTS[variant].appendix,
      "sim_metric": OUTCOME.get(task, ""),
    }
    for scene in SIM_ALL:
      valid = values and scene in (*SIM_SCENES, *HELD_OUT[task])
      found = seeds(values, variant, scene, OUTCOME[task]) if valid else []
      row[f"sim_{scene}"] = 100 * mean_std(found)[0] if found else ""
      row[f"sim_{scene}_deployed"] = (
        _deployed(values, variant, scene, OUTCOME[task]) if valid else ""
      )
    for key, (image_set, measure) in PROBE_SETS.items():
      row[key] = _mean(
        pick(
          probes,
          variant=variant,
          target=target,
          probe="linear",
          set=image_set,
          measure=measure,
        )
      )
    for measure in DISTANCES:
      row[measure] = _mean(pick(distance, variant=variant, measure=measure))
    for key, image in JACCARD.items():
      row[key] = _mean(pick(jaccard, variant=variant, image=image))
    for key, measure in ACTIONS.items():
      row[key] = _mean(pick(actions, variant=variant, measure=measure))
    result = outcome.get(variant, {})
    row["real_successes"] = result.get("successes", "")
    row["real_trials"] = result.get("trials", "")
    row["real_mean_final_overlap"] = result.get("mean_final_overlap", "")
    row["real_mean_final_distance_cm"] = result.get("mean_final_distance_cm", "")
    out.append(row)
  return out


def build(path: Path = OUTPUT) -> Path:
  table = [row for task in style.TASKS for row in rows(task)]
  return write_csv(path.with_suffix(".csv"), table)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="One row per task and variant.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
