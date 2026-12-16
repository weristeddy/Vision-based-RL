from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import MAIN_MEASURE, pick, summary
from vbrl.analysis.probes import STATE_TARGETS, main_target

OUTPUT = output("features/probes", "fig_probes")
GOAL_OUTPUT = output("features/probes", "fig_probes_goal")
TITLES = {"goal_world": "goal shape"}
HEIGHT_CM = 6.2
Y_LABEL = "Probe position error (mm)"
SETS = (
  ("sim_test", "Sim, held-out episodes", 0.35),
  ("sim_twin", "Sim twin", 0.65),
  ("real", "Real", 1.0),
)
GROUP_WIDTH = 0.8
BASELINE_LINE = {"color": "#7f7f7f", "lw": 0.9, "ls": (0, (4, 2)), "zorder": 1}


def plot(path: Path = OUTPUT, panels: list | None = None) -> Path:
  from matplotlib.colors import to_rgba
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  if panels is None:
    panels = [(task, main_target(task)) for task in style.TASKS]
  plt = style.setup()
  figure, axes = plt.subplots(
    1,
    len(panels),
    figsize=(style.FULL_WIDTH * max(len(panels), 2) / 3, HEIGHT_CM * style.CM),
    layout="constrained",
    squeeze=False,
  )
  axes = axes[0]
  table = []
  width = GROUP_WIDTH / len(SETS)
  for axis, letter, (task, target) in zip(axes, "abc", panels, strict=False):
    rows = summary(task, "probes")
    target = target if rows else ""
    rows = [r for r in rows if r["target"] == target and r["probe"] == "linear"]
    variants = style.variants_for({r["variant"] for r in rows})
    for x, variant in enumerate(variants):
      color = style.VARIANTS[variant].color
      for k, (name, _, alpha) in enumerate(SETS):
        row = pick(rows, variant=variant, set=name, measure=MAIN_MEASURE)
        if row is None:
          continue
        mean, low, high = (float(row[c]) for c in ("mean", "ci_low", "ci_high"))
        at = x + (k - (len(SETS) - 1) / 2) * width
        axis.bar(at, mean, width * 0.92, color=to_rgba(color, alpha), lw=0)
        axis.errorbar(
          at, mean, [[mean - low], [high - mean]], color=style.INK, lw=0.6, capsize=1
        )
        table.append(
          {
            "task": task,
            "target": target,
            "variant": variant,
            "set": name,
            "mean_mm": mean,
            "ci_low_mm": low,
            "ci_high_mm": high,
            "median_mm": row["median"],
            "images": row["images"],
            "resampled": row["resampled"],
            "interval": row["interval"],
          }
        )
    baseline = pick(rows, set="mean_baseline", measure=MAIN_MEASURE)
    if baseline is not None:
      axis.axhline(float(baseline["mean"]), **BASELINE_LINE)
      table.append(
        {
          "task": task,
          "target": target,
          "variant": "",
          "set": "mean_baseline",
          "mean_mm": float(baseline["mean"]),
        }
      )
    axis.set_xticks(
      range(len(variants)),
      [style.VARIANTS[v].name for v in variants],
      rotation=45,
      ha="right",
      rotation_mode="anchor",
    )
    axis.tick_params(axis="x", length=0)
    axis.set_xlim(-0.6, max(len(variants), 1) - 0.4)
    axis.set_ylim(bottom=0)
    title = style.TASKS[task].name
    if target in TITLES:
      title += f", {TITLES[target]}"
    if len(panels) > 1:
      style.panel_label(axis, letter, title)
    else:
      axis.set_title(title, loc="left", fontsize=style.PANEL_SIZE, color=style.INK)
    style.clean_axes(axis)
    if axis is axes[0]:
      axis.set_ylabel(Y_LABEL)
  handles = [Patch(color=to_rgba("#52514e", a), label=n) for _, n, a in SETS]
  handles.append(Line2D([], [], label="Predicting the mean", **BASELINE_LINE))
  figure.legend(
    handles=handles, loc="outside upper center", ncol=4 if len(panels) > 1 else 2
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Probe error on held-out sim episodes, twins and real frames."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))
  goals = [
    (task, target)
    for task in style.TASKS
    for target in STATE_TARGETS[task]
    if target != main_target(task)
  ]
  print(plot(GOAL_OUTPUT, goals))


if __name__ == "__main__":
  main()
