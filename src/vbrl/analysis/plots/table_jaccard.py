from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick, summary

OUTPUT = output("features/hirescam", "table_jaccard")
IMAGES = (("sim_twin", "Sim twin"), ("real", "Real"))


def cell(row: dict | None) -> str:
  if row is None:
    return "--"
  mean, low, high = (float(row[k]) for k in ("mean", "ci_low", "ci_high"))
  return f"{mean:.2f} [{low:.2f}, {high:.2f}]"


def build(path: Path = OUTPUT) -> Path:
  data = {task: summary(task, "jaccard") for task in FEATURE_TASKS}
  variants = style.variants_for({r["variant"] for rows in data.values() for r in rows})
  table = []
  for rows in data.values():
    for variant in variants:
      for image, _ in IMAGES:
        row = pick(rows, variant=variant, image=image)
        if row is not None:
          table.append(row)
  header = " & ".join(
    rf"\multicolumn{{2}}{{c}}{{{style.TASKS[t].name}}}" for t in FEATURE_TASKS
  )
  sub = " & ".join(name for _ in FEATURE_TASKS for _, name in IMAGES)
  lines = [
    r"\begin{tabular}{l" + "cc" * len(FEATURE_TASKS) + "}",
    r"\toprule",
    rf" & {header} \\",
    " ".join(
      rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(FEATURE_TASKS))
    ),
    rf"Variant & {sub} \\",
    r"\midrule",
  ]
  for variant in variants:
    cells = [
      cell(pick(data[t], variant=variant, image=image))
      for t in FEATURE_TASKS
      for image, _ in IMAGES
    ]
    lines.append(f"{style.VARIANTS[variant].name} & " + " & ".join(cells) + r" \\")
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(path.with_suffix(".csv"), table)
  path.with_suffix(".tex").write_text("\n".join(lines))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="HiResCAM Jaccard per variant.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
