from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import (
  FEATURE_TASKS,
  MAIN_MEASURE,
  pick,
  summary,
)
from vbrl.analysis.probes import STATE_TARGETS, main_target

TARGET_LABEL = {"goal_world": "goal shape"}

OUTPUT = output("features/probes", "table_probe_models")
SETS = (("sim_test", "Sim"), ("sim_twin", "Twin"), ("real", "Real"))
PROBES = (("linear", "Linear"), ("knn", "kNN"), ("mlp", "MLP"))


def cell(row: dict | None) -> str:
  if row is None:
    return "--"
  return f"{float(row['mean']):.0f} ({float(row['median']):.0f})"


def build(path: Path = OUTPUT) -> Path:
  table, out = [], []
  for task, target in [(t, g) for t in FEATURE_TASKS for g in STATE_TARGETS[t]]:
    rows = [r for r in summary(task, "probes") if r["target"] == target]
    if not rows:
      continue
    title = style.TASKS[task].name
    if target != main_target(task):
      title += f", {TARGET_LABEL[target]}"
    variants = style.variants_for({r["variant"] for r in rows}, appendix=True)
    head = " & ".join(f"{p} {s}" for _, p in PROBES for _, s in SETS)
    lines = [
      rf"\multicolumn{{{1 + len(PROBES) * len(SETS)}}}{{l}}"
      rf"{{\textit{{{title}}}}} \\",
      rf"Variant & {head} \\",
      r"\midrule",
    ]
    for variant in variants:
      cells = []
      for probe, _ in PROBES:
        for where, _ in SETS:
          row = pick(
            rows, variant=variant, probe=probe, set=where, measure=MAIN_MEASURE
          )
          cells.append(cell(row))
          if row is not None:
            table.append(row)
      lines.append(f"{style.VARIANTS[variant].name} & " + " & ".join(cells) + r" \\")
    out += [
      r"\begin{tabular}{l" + "c" * len(PROBES) * len(SETS) + "}",
      r"\toprule",
      *lines,
      r"\bottomrule",
      r"\end{tabular}",
      "",
    ]
  if table:
    write_csv(path.with_suffix(".csv"), table)
  path.with_suffix(".tex").write_text("\n".join(out))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Position error (mm), mean (median), of the three probes."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
