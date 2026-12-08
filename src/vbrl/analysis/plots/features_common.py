from __future__ import annotations

from pathlib import Path
from statistics import fmean

from vbrl.analysis.behavior import read_csv
from vbrl.analysis.feature_summary import summary_path
from vbrl.analysis.plots.common import real

FEATURE_TASKS = ("lift_cube", "push_t", "push_chain")
MAIN_MEASURE = "position_error_mm"


def summary(task: str, kind: str) -> list[dict]:
  if task not in FEATURE_TASKS:
    return []
  path: Path = summary_path(task, kind)
  return read_csv(path) if path.is_file() else []


def pick(rows: list[dict], **match) -> dict | None:
  for row in rows:
    if all(row.get(k) == v for k, v in match.items()):
      return row
  return None


def real_outcome(task: str) -> dict[str, dict]:
  out = {}
  trials = real(task) if task in FEATURE_TASKS else []
  for variant in dict.fromkeys(t["variant"] for t in trials):
    runs = [t for t in trials if t["variant"] == variant]
    successes = sum(t["success"] == "True" for t in runs)
    row = {"successes": successes, "trials": len(runs)}
    if task == "lift_cube":
      row["mean_final_distance_cm"] = 100 * fmean(
        float(t["final_distance_m"]) for t in runs
      )
      row["label"] = f"{successes}/{len(runs)}"
    else:
      row["mean_final_overlap"] = 100 * fmean(float(t["final_overlap"]) for t in runs)
      row["label"] = f"{row['mean_final_overlap']:.0f} %"
    out[variant] = row
  return out


__all__ = ["FEATURE_TASKS", "MAIN_MEASURE", "pick", "real_outcome", "summary"]
