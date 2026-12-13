from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.control import LENGTHS
from vbrl.analysis.error_tolerance import SATURATIONS, TASKS
from vbrl.analysis.plots.common import output

OUTPUT = output("behavior", "table_color_tests")


def _conditions(task: str) -> dict[tuple[str, str], list[dict]]:
  # Per variant and condition, the episodes at the real trial's length: the whole
  # image desaturated (saturation_<task>.csv) and object and goal in their measured
  # real colors (color_match_<task>.csv).
  out: dict = defaultdict(list)
  length = max(LENGTHS[task])
  path = OUT / f"saturation_{task}.csv"
  for r in read_csv(path) if path.is_file() else []:
    if float(r["length_s"]) == length:
      out[(r["variant"], f"image saturation x{float(r['saturation']):g}")].append(r)
  path = OUT / f"color_match_{task}.csv"
  for r in read_csv(path) if path.is_file() else []:
    if float(r["length_s"]) == length:
      out[(r["variant"], "object and goal in real colors")].append(r)
  return out


def summary() -> list[dict]:
  out = []
  for task in TASKS:
    for (variant, condition), rows in _conditions(task).items():
      configs: dict = defaultdict(list)
      for r in rows:
        configs[r["trial"]].append(float(r["success"]))
      means = [np.mean(v) for v in configs.values()]
      out.append(
        {
          "task": task,
          "variant": variant,
          "condition": condition,
          "configurations": len(configs),
          "episodes": len(rows),
          "success": 100 * float(np.mean(means)),
          "success_std": 100 * float(np.std(means, ddof=1)),
          "final_overlap": 100
          * float(np.mean([float(r["final_overlap"]) for r in rows])),
        }
      )
  order = [f"image saturation x{s:g}" for s in SATURATIONS]
  order.append("object and goal in real colors")
  variants = list(style.VARIANTS)
  return sorted(
    out,
    key=lambda r: (
      r["task"],
      variants.index(r["variant"]),
      order.index(r["condition"]),
    ),
  )


def build() -> Any:
  table = summary()
  if not table:
    return None
  lines = [
    r"\begin{tabular}{lllcc}",
    r"\toprule",
    r"Task & Variant & Condition & Success (\%) & Final overlap (\%) \\",
    r"\midrule",
  ]
  for r in table:
    lines.append(
      f"{style.TASKS[r['task']].name} & {style.VARIANTS[r['variant']].name} & "
      f"{r['condition']} & {r['success']:.0f}"
      + r"\,$\pm$\,"
      + f"{r['success_std']:.0f} & {r['final_overlap']:.0f}"
      + r" \\"
    )
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Success from the real starts: desaturated image, real object colors."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
