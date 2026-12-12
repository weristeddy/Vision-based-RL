from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.plots.common import output, real
from vbrl.analysis.real_fits import TASKS, path

OUTPUT = output("behavior", "table_failure_modes")
STILL_M = 0.02
LOW = 0.5
LOST = 0.10
COUNTS = {
  "push": (
    ("still", "Moved < 2 cm"),
    ("low", r"Max.\ overlap < 50\,\%"),
    ("lost", "Progress lost"),
    ("success", "Success"),
  ),
  "lift_cube": (
    ("never_reached", "Never within 3 cm"),
    ("not_grasped", "Reached, never held"),
    ("dropped", "Held, then dropped"),
    ("not_at_goal", "Held, not at goal"),
    ("success", "Success"),
  ),
}
REACH_M = 0.03


def trials(task: str) -> list[dict]:
  # Per trial over its reliably fitted frames: the largest overlap (the end still
  # included), and how far the object's center got from the first fitted frame.
  frames: dict[str, list] = {}
  for r in _read(path(task)):
    if r["reliable"] == "True":
      frames.setdefault(r["trial"], []).append(r)
  out = []
  for t in real(task):
    mine = sorted(frames.get(t["trial"], []), key=lambda r: int(r["step"]))
    final = float(t["final_overlap"])
    overlaps = [float(r["overlap"]) for r in mine] + [final]
    xy = np.array([[float(r["x"]), float(r["y"])] for r in mine]).reshape(-1, 2)
    moved = float(np.linalg.norm(xy - xy[0], axis=1).max()) if len(xy) else np.nan
    best = max(overlaps)
    out.append(
      {
        "task": task,
        "variant": t["variant"],
        "trial": t["trial"],
        "fitted_frames": len(mine),
        "max_overlap": best,
        "final_overlap": final,
        "moved_m": moved,
        "still": moved < STILL_M,
        "low": best < LOW,
        "lost": best - final >= LOST,
        "success": t["success"] == "True",
      }
    )
  return out


def lift_trials() -> list[dict]:
  # Mutually exclusive, in this order: the gripper center never within 3 cm of
  # the cube's start, never holding, holding but not at the end, held at the end
  # but outside 5 cm of the goal, success.
  frames: dict[str, list] = {}
  for r in _read(path("lift_cube")):
    frames.setdefault(r["trial"], []).append(r)
  out = []
  for t in real("lift_cube"):
    mine = sorted(frames[t["trial"]], key=lambda r: int(r["step"]))
    held = [r["holding"] == "True" for r in mine]
    first = held.index(True) if any(held) else len(mine)
    reached = any(float(r["gripper_cube_m"]) < REACH_M for r in mine[: first + 1])
    success, holding = t["success"] == "True", t["holding"] == "True"
    flags = {
      "never_reached": not reached and not any(held),
      "not_grasped": reached and not any(held),
      "dropped": any(held) and not holding,
      "not_at_goal": holding and not success,
      "success": success,
    }
    out.append(
      {
        "task": "lift_cube",
        "variant": t["variant"],
        "trial": t["trial"],
        "start_fit_reliable": mine[0]["start_fit_reliable"],
        "final_distance_m": float(t["final_distance_m"]),
        **flags,
      }
    )
  return out


def build() -> Any:
  per_trial, table, lines = [], [], []
  for task in TASKS:
    found = lift_trials() if task == "lift_cube" else trials(task)
    if not found:
      continue
    counts = COUNTS["lift_cube" if task == "lift_cube" else "push"]
    head = " & ".join(label for _, label in counts)
    extra = (
      "Final distance (cm)"
      if task == "lift_cube"
      else (r"Max.\ overlap (\%) & Final overlap (\%)")
    )
    width = len(counts) + (3 if task == "lift_cube" else 4)
    per_trial += found
    lines += [
      r"\begin{tabular}{l" + "c" * (width - 1) + "}",
      r"\toprule",
      rf"\multicolumn{{{width}}}{{l}}{{\textit{{{style.TASKS[task].name}}}}} \\",
      rf"Variant & Trials & {head} & {extra} \\",
      r"\midrule",
    ]
    for variant in style.variants_for({r["variant"] for r in found}, appendix=True):
      mine = [r for r in found if r["variant"] == variant]
      row = {"task": task, "variant": variant, "trials": len(mine)}
      row |= {key: sum(r[key] for r in mine) for key, _ in counts}
      if task == "lift_cube":
        row["mean_final_distance_cm"] = 100 * np.mean(
          [r["final_distance_m"] for r in mine]
        )
        means = [f"{row['mean_final_distance_cm']:.1f}"]
      else:
        row["mean_max_overlap"] = 100 * np.mean([r["max_overlap"] for r in mine])
        row["mean_final_overlap"] = 100 * np.mean([r["final_overlap"] for r in mine])
        means = [f"{row['mean_max_overlap']:.0f}", f"{row['mean_final_overlap']:.0f}"]
      table.append(row)
      cells = [str(row["trials"]), *(str(row[k]) for k, _ in counts), *means]
      lines.append(f"{style.VARIANTS[variant].name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
  if not table:
    return None
  write_csv(OUTPUT.with_name("failure_modes_trials.csv"), per_trial)
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(description="Real failure modes, every task.").parse_args(
    argv
  )
  print(build())


if __name__ == "__main__":
  main()
