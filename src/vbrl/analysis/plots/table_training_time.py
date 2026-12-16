from __future__ import annotations

import argparse
from statistics import fmean
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.plots.common import output

OUTPUT = output("behavior", "table_training_time")
TASKS = ("lift_cube", "push_t", "push_chain")


def summary() -> list[dict]:
  out = []
  for task in TASKS:
    path = OUT / f"training_time_{task}.csv"
    if not path.is_file():
      continue
    rows = read_csv(path)
    present = {r["variant"] for r in rows}
    for variant in [*style.variants_for(present, appendix=True), "Teacher"]:
      mine = [r for r in rows if r["variant"] == variant]
      if not mine:
        continue
      out.append(
        {
          "task": task,
          "variant": variant,
          "runs": len(mine),
          "iterations": mine[0]["iterations"],
          "runtime_h": fmean(float(r["runtime_h"]) for r in mine),
          "peak_vram_gb": fmean(float(r["peak_vram_gb"]) for r in mine),
        }
      )
  return out


def build() -> Any:
  table = summary()
  if not table:
    return None
  tasks = [t for t in TASKS if any(r["task"] == t for r in table)]
  cell = {(r["task"], r["variant"]): r for r in table}
  variants = [v for v in [*style.VARIANTS, "Teacher"] if any(k[1] == v for k in cell)]
  heads = []
  for task in tasks:
    iterations = {
      r["iterations"] for r in table if r["task"] == task and r["variant"] != "Teacher"
    }
    label = style.TASKS[task].name
    if len(iterations) == 1:
      label += f" ({int(next(iter(iterations))) // 1000}k it.)"
    heads.append(rf"\multicolumn{{2}}{{c}}{{{label}}}")
  lines = [
    r"\begin{tabular}{l" + "rr" * len(tasks) + "}",
    r"\toprule",
    " & " + " & ".join(heads) + r" \\",
    "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(tasks))),
    "Variant" + " & Time (h) & VRAM (GB)" * len(tasks) + r" \\",
    r"\midrule",
  ]
  for variant in variants:
    if variant == "Teacher":
      lines.append(r"\midrule")
    name = "Teacher" if variant == "Teacher" else style.VARIANTS[variant].name
    cells = []
    for task in tasks:
      r = cell.get((task, variant))
      cells += (
        ["--", "--"]
        if r is None
        else [f"{r['runtime_h']:.1f}", f"{r['peak_vram_gb']:.1f}"]
      )
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
  lines += [
    r"\bottomrule",
    r"\end{tabular}",
    "% Mean over seeds. Time: W&B _runtime, training and the evaluation after it."
    " VRAM: peak system/gpu.<i>.memoryAllocatedBytes up to the last training log,"
    " mean over the run's GPUs, 1e9 bytes. Teacher iterations: "
    + ", ".join(
      f"{style.TASKS[t].name} {cell[(t, 'Teacher')]['iterations']}"
      for t in tasks
      if (t, "Teacher") in cell
    )
    + ".",
    "",
  ]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Training time and peak GPU memory per variant."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
