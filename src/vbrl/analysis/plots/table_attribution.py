from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.action_gap import paths
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.control import LENGTHS
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.plots.common import output

OUTPUT = output("behavior", "table_attribution")
# Each trial's mode, the first that applies.
MODES = {
  "lift_cube": ("success", "never_reached", "not_grasped", "dropped", "not_at_goal"),
  "push_t": ("success", "still", "lost", "low"),
}
MODES["push_chain"] = MODES["push_t"]
LABELS = {
  "success": "Success",
  "never_reached": "Never within 3 cm",
  "not_grasped": "Reached, never held",
  "dropped": "Held, then dropped",
  "not_at_goal": "Held, not at goal",
  "still": "Moved < 2 cm",
  "lost": "Progress lost",
  "low": r"Max.\ overlap < 50\,\%",
  "other": "Other failure",
}


def _mode(task: str, trial: dict) -> str:
  return next((m for m in MODES[task] if trial[m] == "True"), "other")


def _sim_success(task: str) -> dict:
  # Per trial: the deployed policy's success in simulation from that trial's start
  # and goal, at the real trial's length (control experiment).
  path = OUT / f"control_{task}.csv"
  if not path.is_file():
    return {}
  found = defaultdict(list)
  for r in read_csv(path):
    if r["policy"] != "Teacher" and float(r["length_s"]) == max(LENGTHS[task]):
      found[r["trial"]].append(float(r["success"]))
  return {trial: float(np.mean(v)) for trial, v in found.items()}


def _action_gap(task: str) -> dict:
  # Per trial: mean |pi(real) - pi(twin)| over its pairs, divided by the variant's
  # mean |pi(twin_i) - pi(twin_j)| (the action gap, per trial).
  path = paths(task)["pairs"]
  rows = _read(path) if path.is_file() else []
  spread = defaultdict(list)
  gaps = defaultdict(list)
  for r in rows:
    spread[r["variant"]].append(float(r["twin_twin"]))
    gaps[(r["variant"], r["trial"])].append(float(r["real_twin"]))
  scale = {v: np.mean(x) for v, x in spread.items()}
  return {key: float(np.mean(v) / scale[key[0]]) for key, v in gaps.items()}


def per_trial() -> list[dict]:
  trials = read_csv(OUT / "failure_modes_trials.csv")
  out = []
  for task in style.TASKS:
    sim, gap = _sim_success(task), _action_gap(task)
    for t in (r for r in trials if r["task"] == task):
      out.append(
        {
          "task": task,
          "variant": t["variant"],
          "trial": t["trial"],
          "mode": _mode(task, t),
          "sim_success": sim.get(t["trial"], ""),
          "action_gap": gap.get((t["variant"], t["trial"]), ""),
        }
      )
  return out


def _mean(values: list) -> Any:
  values = [v for v in values if v != ""]
  return float(np.mean(values)) if values else ""


def build() -> Any:
  rows = per_trial()
  table, lines = [], []
  for task in style.TASKS:
    mine = [r for r in rows if r["task"] == task]
    if not mine:
      continue
    lines += [
      r"\begin{tabular}{llccc}",
      r"\toprule",
      rf"\multicolumn{{5}}{{l}}{{\textit{{{style.TASKS[task].name}}}}} \\",
      r"Variant & Real outcome & Trials & Sim success from these starts (\%) & "
      r"Action gap \\",
      r"\midrule",
    ]
    for variant in style.variants_for({r["variant"] for r in mine}, appendix=True):
      for mode in (*MODES[task], "other"):
        group = [r for r in mine if (r["variant"], r["mode"]) == (variant, mode)]
        if not group:
          continue
        sim = _mean([r["sim_success"] for r in group])
        gap = _mean([r["action_gap"] for r in group])
        table.append(
          {
            "task": task,
            "variant": variant,
            "mode": mode,
            "trials": len(group),
            "sim_success": sim,
            "action_gap": gap,
            "trials_with_pairs": sum(r["action_gap"] != "" for r in group),
          }
        )
        cells = [
          "--" if sim == "" else f"{100 * sim:.0f}",
          "--" if gap == "" else f"{gap:.2f}",
        ]
        lines.append(
          f"{style.VARIANTS[variant].name} & {LABELS[mode]} & {len(group)} & "
          + " & ".join(cells)
          + r" \\"
        )
      lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", ""]
  if not table:
    return None
  write_csv(OUTPUT.with_name("attribution_trials.csv"), rows)
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Why real trials fail: simulation from the same start, action gap."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
