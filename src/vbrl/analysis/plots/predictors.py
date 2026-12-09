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


def rows(task: str) -> list[dict]:
  values = sim(task) if task in OUTCOME else []
  probes, distance = summary(task, "probes"), summary(task, "distance")
  jaccard, outcome = summary(task, "jaccard"), real_outcome(task)
  present = {r["variant"] for r in values} | set(outcome)
  out = []
  for variant in style.variants_for(present, appendix=True):
    row: dict[str, Any] = {
      "task": task,
      "variant": variant,
      "appendix_only": style.VARIANTS[variant].appendix,
      "sim_metric": OUTCOME.get(task, ""),
    }
    for scene in (*SIM_SCENES, *HELD_OUT["push_t"]):
      found = (
        seeds(values, variant, scene, OUTCOME[task])
        if values and scene in (*SIM_SCENES, *HELD_OUT[task])
        else []
      )
      row[f"sim_{scene}"] = 100 * mean_std(found)[0] if found else ""
    for key, found in (
      (
        "probe_error_real_mm",
        pick(
          probes,
          variant=variant,
          target=main_target(task) if task in TARGETS else "",
          probe="linear",
          set="real",
          measure=MAIN_MEASURE,
        ),
      ),
      ("r_real", pick(distance, variant=variant, measure="r_real")),
      ("jaccard_real", pick(jaccard, variant=variant, image="real")),
    ):
      row[key] = float(found["mean"]) if found else ""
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
