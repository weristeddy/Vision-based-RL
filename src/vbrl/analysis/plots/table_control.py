from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.plots.common import output

OUTPUT = output("behavior", "table_control")
MEASURES = {
  "lift_cube": (
    ("success", "Success (%)", 100),
    ("final_distance_m", "Final distance (cm)", 100),
  ),
  "push_t": (
    ("success", "Success (%)", 100),
    ("final_overlap", "Final overlap (%)", 100),
    ("max_overlap", "Max. overlap (%)", 100),
  ),
}
MEASURES["push_chain"] = MEASURES["push_t"]


def rows(task: str) -> list[dict]:
  path = OUT / f"control_{task}.csv"
  return read_csv(path) if path.is_file() else []


def summary(task: str) -> list[dict]:
  # Mean over episodes, standard deviation over the configurations' means.
  groups: dict = defaultdict(lambda: defaultdict(list))
  for r in rows(task):
    groups[(r["policy"], float(r["length_s"]))][r["trial"]].append(r)
  out = []
  for (policy, length), configs in groups.items():
    row = {
      "task": task,
      "policy": policy,
      "length_s": length,
      "configurations": len(configs),
      "episodes": sum(len(v) for v in configs.values()),
    }
    for measure, _, scale in MEASURES[task]:
      means = [
        scale * np.mean([float(r[measure]) for r in v]) for v in configs.values()
      ]
      row[measure] = float(np.mean(means))
      row[f"{measure}_std"] = float(np.std(means, ddof=1))
    out.append(row)
  order = [*style.VARIANTS, "Teacher"]
  return sorted(out, key=lambda r: (order.index(r["policy"]), r["length_s"]))


def name(policy: str) -> str:
  return policy if policy == "Teacher" else style.VARIANTS[policy].name


def build() -> Any:
  table, lines = [], []
  for task in style.TASKS:
    found = summary(task)
    if not found:
      continue
    table += found
    measures = MEASURES[task]
    lines += [
      r"\begin{tabular}{ll" + "c" * len(measures) + "}",
      r"\toprule",
      rf"\multicolumn{{{2 + len(measures)}}}{{l}}{{\textit{{{style.TASKS[task].name}}}}} \\",
      "Policy & Length (s) & " + " & ".join(label for _, label, _ in measures) + r" \\",
      r"\midrule",
    ]
    for r in found:
      cells = [
        f"{r[m]:.0f}" + r"\,$\pm$\," + f"{r[f'{m}_std']:.0f}"
        if m != "final_distance_m"
        else f"{r[m]:.1f}" + r"\,$\pm$\," + f"{r[f'{m}_std']:.1f}"
        for m, _, _ in measures
      ]
      lines.append(
        f"{name(r['policy'])} & {r['length_s']:.0f} & " + " & ".join(cells) + r" \\"
      )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
  if not table:
    return None
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Simulated episodes from the real starts."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
