from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick, summary
from vbrl.analysis.probes import CHAIN, TARGETS

OUTPUT = output("features", "table_features")
SETS = (("sim_test", "Sim"), ("sim_twin", "Twin"), ("real", "Real"))
TARGET_NAMES = {
  "object_world": "object pose in the arm's frame",
  "cube_gripper": "cube relative to the gripper",
  "cube_world": "cube position in the arm's frame",
  "chain_world": "chain pose in the arm's frame",
  "goal_world": "goal shape in the arm's frame",
}


def measures(spec: Any) -> list[tuple[str, str]]:
  positions, angles = spec
  return [
    *((f"{c}_error_mm", f"${c}$ (mm)") for c in positions),
    ("position_error_mm", "pos. (mm)"),
    *((f"{c}_error_deg", f"{c.replace('_', ' ')} (deg)") for c in angles),
    *([("keypoint_error_mm", "keyp. (mm)")] if spec == CHAIN else []),
  ]


def cell(row: dict | None, digits: int = 1) -> str:
  if row is None:
    return "--"
  mean, low, high = (float(row[k]) for k in ("mean", "ci_low", "ci_high"))
  return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def build(path: Path = OUTPUT) -> Path:
  table, out = [], []
  for task in FEATURE_TASKS:
    probes, distance = summary(task, "probes"), summary(task, "distance")
    for target, spec in TARGETS[task].items():
      rows = [r for r in probes if r["target"] == target and r["probe"] == "linear"]
      variants = style.variants_for({r["variant"] for r in rows}, appendix=True)
      columns = measures(spec)
      width = 1 + len(SETS) * len(columns) + 1
      lines = [
        rf"\multicolumn{{{width}}}{{l}}{{\textit{{{style.TASKS[task].name}, "
        rf"{TARGET_NAMES[target]}}}}} \\",
        "Variant & "
        + " & ".join(f"{s} {n}" for _, n in columns for _, s in SETS)
        + r" & $r_\mathrm{real}$ \\",
        r"\midrule",
      ]
      for variant in variants:
        cells = []
        for measure, _ in columns:
          for where, _ in SETS:
            row = pick(rows, variant=variant, set=where, measure=measure)
            cells.append(cell(row))
            if row is not None:
              table.append(row)
        r = pick(distance, variant=variant, measure="r_real")
        cells.append(cell(r, 2))
        lines.append(f"{style.VARIANTS[variant].name} & " + " & ".join(cells) + r" \\")
      baseline = [
        cell(pick(rows, set="mean_baseline", measure=m)) if w == "sim_twin" else ""
        for m, _ in columns
        for w, _ in SETS
      ]
      lines.append("Mean baseline & " + " & ".join(baseline) + r" & \\")
      out += [
        r"\begin{tabular}{l" + "c" * (width - 1) + "}",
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
  parser = argparse.ArgumentParser(description="Appendix table of feature measures.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
