from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import DISTANCE, DISTANCE_MEANING, write_csv
from vbrl.analysis.plots.common import (
  OUTCOME,
  SUCCESS,
  mean_std,
  output,
  real,
  seeds,
  sim,
)
from vbrl.analysis.stats import spearman

OUTPUT = output("behavior", "table_main")
TASKS = ("lift_cube", "push_t", "push_chain")
TRIALS = 15
# Sim (mean over seeds) against real (mean over trials) per variant. The push tasks
# rank by final overlap (Chain Pushing has no real success); every task also by
# final distance.
CORRELATIONS = {
  "lift_cube": (
    ("success", "sim_success_mean", "real_successes"),
    ("final distance", "sim_distance_cm_mean", "real_mean_distance_cm"),
  ),
  "push_t": (
    ("final overlap", "sim_overlap_mean", "real_mean_overlap"),
    ("final distance", "sim_distance_cm_mean", "real_mean_distance_cm"),
  ),
}
CORRELATIONS["push_chain"] = CORRELATIONS["push_t"]


def rows(task: str) -> list[dict]:
  values, trials = sim(task), real(task)
  out = []
  for variant in [*style.variants_for({r["variant"] for r in values}), "Teacher"]:
    mean, std = mean_std(seeds(values, variant, "training", SUCCESS[task]))
    distance, spread = mean_std(seeds(values, variant, "training", DISTANCE[task]))
    runs = [t for t in trials if t["variant"] == variant]
    row = {
      "task": task,
      "variant": variant,
      "sim_success_mean": 100 * mean,
      "sim_success_std": 100 * std,
      "sim_overlap_mean": 100
      * mean_std(seeds(values, variant, "training", OUTCOME[task]))[0],
      "sim_distance_cm_mean": 100 * distance,
      "sim_distance_cm_std": 100 * spread,
      "distance": DISTANCE_MEANING[task],
      "seeds": len(seeds(values, variant, "training", SUCCESS[task])),
      "real_successes": sum(t["success"] == "True" for t in runs) if runs else "",
      "real_trials": len(runs) if runs else "",
      "real_median_overlap": "",
      "real_median_distance_cm": "",
      "real_mean_overlap": "",
      "real_mean_distance_cm": "",
    }
    if runs and task != "lift_cube":
      overlaps = [100 * float(t["final_overlap"]) for t in runs]
      row["real_median_overlap"] = median(overlaps)
      row["real_mean_overlap"] = fmean(overlaps)
    if runs:
      distances = [100 * float(t["final_distance_m"]) for t in runs]
      row["real_median_distance_cm"] = median(distances)
      row["real_mean_distance_cm"] = fmean(distances)
    out.append(row)
  students = [r for r in out if r["variant"] != "Teacher" and r["real_trials"]]
  for measure, simulated, measured in CORRELATIONS[task]:
    rho, low, high, kept = spearman(
      [r[simulated] for r in students], [r[measured] for r in students]
    )
    out.append(
      {
        "task": task,
        "variant": f"Spearman rho (sim vs real {measure})",
        "measure": measure,
        "rho": rho,
        "rho_ci_low": low,
        "rho_ci_high": high,
        "bootstrap_resamples_kept": kept,
        "points": len(students),
      }
    )
  return out


def _number(value: Any, digits: int = 1) -> str:
  if value in ("", None) or (isinstance(value, float) and math.isnan(value)):
    return "--"
  return f"{value:.{digits}f}"


def latex(table: list[dict]) -> str:
  lines = [
    r"\begin{tabular}{lccccc}",
    r"\toprule",
    r" & Sim success (\%) & Sim distance (cm) & Real successes & Real median"
    r" & Real median \\",
    r"Variant & mean $\pm$ std & mean $\pm$ std & (of 15) & overlap (\%)"
    r" & distance (cm) \\",
    r"\midrule",
  ]
  for i, task in enumerate(TASKS):
    if i:
      lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{style.TASKS[task].name}}}}} \\")
    for row in (r for r in table if r["task"] == task):
      if "rho" in row:
        rho = (
          "--"
          if np.isnan(row["rho"])
          else (
            f"$\\rho = {row['rho']:.2f}$ "
            f"[{row['rho_ci_low']:.2f}, {row['rho_ci_high']:.2f}]"
          )
        )
        lines.append(
          rf"\multicolumn{{6}}{{l}}{{Spearman sim vs.\ real {row['measure']}:"
          rf" {rho}}} \\"
        )
        continue
      name = (
        "Teacher"
        if row["variant"] == "Teacher"
        else style.VARIANTS[row["variant"]].name
      )
      sim_cell = (
        "--"
        if math.isnan(row["sim_success_mean"])
        else f"{row['sim_success_mean']:.1f} $\\pm$ {row['sim_success_std']:.1f}"
      )
      if row["variant"] == "Teacher":
        sim_cell = (
          "--"
          if math.isnan(row["sim_success_mean"])
          else f"{row['sim_success_mean']:.1f}"
        )
      distance_cell = (
        "--"
        if math.isnan(row["sim_distance_cm_mean"])
        else f"{row['sim_distance_cm_mean']:.1f} $\\pm$ {row['sim_distance_cm_std']:.1f}"
      )
      if row["variant"] == "Teacher" and distance_cell != "--":
        distance_cell = f"{row['sim_distance_cm_mean']:.1f}"
      real_cell = (
        f"{row['real_successes']}/{row['real_trials']}" if row["real_trials"] else "--"
      )
      lines.append(
        f"{name} & {sim_cell} & {distance_cell} & {real_cell} & "
        f"{_number(row['real_median_overlap'])} & "
        f"{_number(row['real_median_distance_cm'])} \\\\"
      )
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  table = [row for task in TASKS for row in rows(task)]
  write_csv(path.with_suffix(".csv"), table)
  path.with_suffix(".tex").write_text(latex(table))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Main results table.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
