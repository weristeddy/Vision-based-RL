from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, write_csv
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.plots.common import output
from vbrl.analysis.top_contact import TASKS

OUTPUT = output("behavior", "table_top_contact")
SOURCES = ("sim", "real")


def summary(task: str) -> list[dict]:
  path = OUT / f"top_contact_{task}.csv.gz"
  groups: dict = defaultdict(list)
  for r in _read(path) if path.is_file() else []:
    groups[(r["variant"], r["source"])].append(r)
  out = []
  for variant in style.variants_for({v for v, _ in groups}, appendix=True):
    for source in SOURCES:
      rows = groups.get((variant, source), [])
      if not rows:
        continue
      side = [float(r["lowest_pad_m"]) for r in rows if r["near_side"] == "True"]
      out.append(
        {
          "task": task,
          "variant": variant,
          "source": source,
          "frames": len(rows),
          "over_object": float(np.mean([r["over_object"] == "True" for r in rows])),
          "top_contact": float(np.mean([r["top_contact"] == "True" for r in rows])),
          "side_push_frames": len(side),
          "side_push_pad_height_mm": 1000 * float(np.median(side)) if side else "",
        }
      )
  return out


def build() -> Any:
  table, lines = (
    [],
    [
      r"\begin{tabular}{llcccccc}",
      r"\toprule",
      r"& & \multicolumn{2}{c}{Over the object (\%)} & "
      r"\multicolumn{2}{c}{On the top face (\%)} & "
      r"\multicolumn{2}{c}{Side-push pad height (mm)} \\",
      r"Task & Variant & Sim & Real & Sim & Real & Sim & Real \\",
      r"\midrule",
    ],
  )
  for task in TASKS:
    rows = summary(task)
    table += rows
    for variant in dict.fromkeys(r["variant"] for r in rows):
      found = {r["source"]: r for r in rows if r["variant"] == variant}
      if set(found) != set(SOURCES):
        continue
      cells = []
      for key, scale, digits in (
        ("over_object", 100, 0),
        ("top_contact", 100, 0),
        ("side_push_pad_height_mm", 1, 0),
      ):
        for source in SOURCES:
          value = found[source][key]
          cells.append("--" if value == "" else f"{scale * value:.{digits}f}")
      lines.append(
        f"{style.TASKS[task].name} & {style.VARIANTS[variant].name} & "
        + " & ".join(cells)
        + r" \\"
      )
  if not table:
    return None
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Fingertips over and on top of the object, simulation and robot."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
