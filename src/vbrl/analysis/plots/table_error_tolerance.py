from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.control import LENGTHS
from vbrl.analysis.error_tolerance import TASKS
from vbrl.analysis.plots.common import output

OUTPUT = output("behavior", "table_error_tolerance")


def summary() -> list[dict]:
  # Mean over episodes at the real trial's length, std over the configurations.
  out = []
  for task in TASKS:
    path = OUT / f"error_tolerance_{task}.csv"
    if not path.is_file():
      continue
    groups: dict = defaultdict(lambda: defaultdict(list))
    for r in read_csv(path):
      if float(r["length_s"]) == max(LENGTHS[task]):
        groups[(r["variant"], int(r["shift_px"]))][r["trial"]].append(r)
    for (variant, pixels), configs in sorted(groups.items()):
      success = [np.mean([float(r["success"]) for r in v]) for v in configs.values()]
      final = [
        np.mean([float(r["final_overlap"]) for r in v]) for v in configs.values()
      ]
      out.append(
        {
          "task": task,
          "variant": variant,
          "shift_px": pixels,
          "configurations": len(configs),
          "success": 100 * float(np.mean(success)),
          "success_std": 100 * float(np.std(success, ddof=1)),
          "final_overlap": 100 * float(np.mean(final)),
        }
      )
  return out


def build() -> Any:
  table = summary()
  if not table:
    return None
  lines = [
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"Task & Variant & Image shift (px) & Success (\%) & Final overlap (\%) \\",
    r"\midrule",
  ]
  for r in table:
    lines.append(
      f"{style.TASKS[r['task']].name} & {style.VARIANTS[r['variant']].name} & "
      f"{r['shift_px']} & {r['success']:.0f}"
      + r"\,$\pm$\,"
      + f"{r['success_std']:.0f} & "
      f"{r['final_overlap']:.0f}" + r" \\"
    )
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Success from the real starts with a systematic image shift."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
