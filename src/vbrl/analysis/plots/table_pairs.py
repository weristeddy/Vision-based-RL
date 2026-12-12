from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.plots.common import output

OUTPUT = output("features", "table_pairs")
ROWS = (
  ("trials", "Trials"),
  ("candidate_frames", "Candidate frames"),
  ("fit_unreliable", "Object fit unreliable"),
  ("out_of_view", "Object out of view"),
  ("iou_below_threshold", "Object IoU $<$ 0.8"),
  ("beyond_home", "Arm beyond home distance"),
  ("kept_pairs", "Kept pairs"),
  ("trials_with_pairs", "Trials with $\\geq$ 1 pair"),
)


def counts(task: str) -> list[dict]:
  path = style.RESULTS / "features" / f"pairs_summary_{task}.csv"
  return read_csv(path) if path.is_file() else []


def build(path: Path = OUTPUT) -> Path:
  data = {task: counts(task) for task in style.TASKS}
  total = {
    task: next((r for r in rows if r["variant"] == r["goal"] == "all"), {})
    for task, rows in data.items()
  }
  kept = {
    task: {r["variant"]: r["kept_pairs"] for r in rows if r["goal"] == "all"}
    for task, rows in data.items()
  }
  variants = style.variants_for({v for k in kept.values() for v in k}, appendix=True)
  table = [
    {"row": key, "label": label, **{t: total[t].get(key, "") for t in style.TASKS}}
    for key, label in ROWS
  ]
  table += [
    {
      "row": f"kept_pairs_{variant}",
      "label": style.VARIANTS[variant].name,
      **{t: kept[t].get(variant, "") for t in style.TASKS},
    }
    for variant in variants
  ]
  header = " & ".join(style.TASKS[t].name for t in style.TASKS)
  lines = [
    r"\begin{tabular}{l" + "r" * len(style.TASKS) + "}",
    r"\toprule",
    rf" & {header} \\",
    r"\midrule",
  ]
  for row in table[: len(ROWS)]:
    cells = " & ".join(str(row[t]) or "--" for t in style.TASKS)
    lines.append(f"{row['label']} & {cells} \\\\")
  lines += [
    r"\midrule",
    rf"\multicolumn{{{1 + len(style.TASKS)}}}{{l}}{{\textit{{Kept pairs per variant}}}} \\",
  ]
  for row in table[len(ROWS) :]:
    cells = " & ".join(str(row[t]) or "--" for t in style.TASKS)
    lines.append(f"{row['label']} & {cells} \\\\")
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(path.with_suffix(".csv"), table)
  path.with_suffix(".tex").write_text("\n".join(lines))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Real-frame selection per task.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
