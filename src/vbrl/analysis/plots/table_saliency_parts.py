from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick
from vbrl.analysis.saliency_parts import path as parts_path

OUTPUT = output("features/hirescam", "table_saliency_parts")
PARTS = (("gripper", "Gripper"), ("object", "Object"), ("goal", "Goal"))
MEASURES = (("mass_share", "mass"), ("coverage", "salient"))
IMAGES = ("sim_twin", "real")


def data(task: str) -> list[dict]:
  return read_csv(parts_path(task)) if parts_path(task).is_file() else []


def cell(rows: list[dict], variant: str, part: str, measure: str) -> str:
  values = [
    pick(rows, variant=variant, image=image, part=part, measure=measure)
    for image in IMAGES
  ]
  if not all(values):
    return "--"
  return r" $\to$ ".join(f"{100 * float(v['mean']):.0f}" for v in values)


def latex(tables: dict[str, list[dict]]) -> str:
  lines = []
  for task, rows in tables.items():
    parts = [(p, n) for p, n in PARTS if any(r["part"] == p for r in rows)]
    variants = style.variants_for({r["variant"] for r in rows})
    columns = [(p, m) for p, _ in parts for m, _ in MEASURES]
    header = " & ".join(
      rf"\multicolumn{{{len(MEASURES)}}}{{c}}{{{name}}}" for _, name in parts
    )
    sub = " & ".join(label for _ in parts for _, label in MEASURES)
    area = " & ".join(
      rf"\multicolumn{{{len(MEASURES)}}}{{c}}{{"
      + f"{100 * float(pick(rows, part=p, measure='area_share')['mean']):.1f}"
      + "}"
      for p, _ in parts
    )
    lines += [
      rf"% {style.TASKS[task].name}; % of the map's mass on the part, and % of the "
      r"part's pixels among the top pixels; twin $\to$ real",
      r"\begin{tabular}{l" + "c" * len(columns) + "}",
      r"\toprule",
      rf" & {header} \\",
      rf"Variant & {sub} \\",
      r"\midrule",
    ]
    for variant in variants:
      cells = " & ".join(cell(rows, variant, p, m) for p, m in columns)
      lines.append(f"{style.VARIANTS[variant].name} & {cells} \\\\")
    lines += [
      r"\midrule",
      rf"Share of the image (\%) & {area} \\",
      r"\bottomrule",
      r"\end{tabular}",
      "",
    ]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  tables = {task: data(task) for task in FEATURE_TASKS}
  tables = {task: rows for task, rows in tables.items() if rows}
  write_csv(
    path.with_suffix(".csv"),
    [
      r
      for rows in tables.values()
      for r in rows
      if r["part"] in dict(PARTS) and r["measure"] in (*dict(MEASURES), "area_share")
    ],
  )
  path.with_suffix(".tex").write_text(latex(tables))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="HiResCAM mass and top pixels per part (gripper, object, goal)."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
