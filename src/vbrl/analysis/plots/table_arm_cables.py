from __future__ import annotations

import argparse
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.mechanism_bars import rows

OUTPUT = output("features/mechanism", "table_arm_cables")
PARTS = (("arm", "Arm"), ("cables", "Cables"), ("arm_cables", "Arm with cables"))
MEASURE = "D_part / D_real"


def build() -> Any:
  table, lines = (
    [],
    [
      r"\begin{tabular}{ll" + "c" * len(PARTS) + "}",
      r"\toprule",
      "Task & Variant & " + " & ".join(label for _, label in PARTS) + r" \\",
      r"\midrule",
    ],
  )
  for task in style.TASKS:
    found = [r for r in rows("split", task) if r["measure"] == MEASURE]
    for variant in style.variants_for({r["variant"] for r in found}, appendix=True):
      cells = []
      for part, _ in PARTS:
        row = next(r for r in found if (r["variant"], r["part"]) == (variant, part))
        table.append(
          {
            k: row[k]
            for k in (
              "task",
              "variant",
              "part",
              "measure",
              "mean",
              "ci_low",
              "ci_high",
              "pairs",
              "image_fraction",
            )
          }
        )
        cells.append(
          f"{float(row['mean']):.2f} [{float(row['ci_low']):.2f}, {float(row['ci_high']):.2f}]"
        )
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
    description="Share of D_real: arm with and without cables."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
