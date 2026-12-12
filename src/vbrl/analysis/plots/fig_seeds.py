from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.plots.common import OUTCOME, OUTCOME_LABEL, sim
from vbrl.analysis.plots.fig_learning_curves import METRIC, Y_LABEL

HEIGHT_CM = 6.0
SCENES = (("training", "Training", True), ("wood049", "Reference", False))
OFFSET = 0.18


def seeds(task: str) -> list[dict]:
  values = sim(task)
  out = []
  for variant in style.variants_for({r["variant"] for r in values}, appendix=True):
    for scene, _, _ in SCENES:
      for r in values:
        if (r["variant"], r["scene"], r["metric"]) == (variant, scene, OUTCOME[task]):
          out.append(
            {
              "task": task,
              "variant": variant,
              "scene": scene,
              "run": r["run"],
              "seed": r["seed"],
              "deployed": r["deployed"],
              "metric": OUTCOME[task],
              "value": 100 * float(r["value"]),
            }
          )
  return out


def teacher(task: str) -> list[dict]:
  path = OUT / f"learning_curves_{task}.csv"
  rows = read_csv(path) if path.is_file() else []
  return sorted(
    (
      {"iteration": int(r["iteration"]), "value": 100 * float(r["value"])}
      for r in rows
      if r["variant"] == "Teacher" and r["metric"] == METRIC[task]
    ),
    key=lambda r: r["iteration"],
  )


def plot(task: str) -> Any:
  from matplotlib.lines import Line2D

  plt = style.setup()
  figure, (left, right) = plt.subplots(
    1,
    2,
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    width_ratios=(2.2, 1),
    layout="constrained",
  )
  points = seeds(task)
  variants = list(dict.fromkeys(r["variant"] for r in points))
  for x, variant in enumerate(variants):
    spec = style.VARIANTS[variant]
    for k, (scene, _, filled) in enumerate(SCENES):
      mine = [
        r["value"] for r in points if (r["variant"], r["scene"]) == (variant, scene)
      ]
      offset = (k - 0.5) * 2 * OFFSET
      left.scatter(
        [x + offset] * len(mine),
        mine,
        marker=spec.marker,
        s=14,
        color=spec.color if filled else "white",
        edgecolors=spec.color,
        linewidths=0.8,
        zorder=3,
      )
      if mine:
        left.plot(
          [x + offset - 0.12, x + offset + 0.12],
          [np.mean(mine)] * 2,
          color=style.INK,
          lw=1,
        )
  left.set_ylabel(OUTCOME_LABEL[task])
  left.set_ylim(0, 102)
  style.clean_axes(left)
  left.set_xticks(
    range(len(variants)),
    [style.VARIANTS[v].name for v in variants],
    rotation=35,
    ha="right",
    rotation_mode="anchor",
  )
  left.tick_params(axis="x", length=0)
  style.panel_label(left, "a", "Students, per seed")
  curve = teacher(task)
  right.plot(
    [r["iteration"] for r in curve],
    [r["value"] for r in curve],
    color=style.TEACHER_COLOR,
    lw=style.CURVE_WIDTH,
  )
  right.set_xlabel("Iteration")
  right.set_ylabel(Y_LABEL[task])
  right.set_ylim(0, 102)
  style.clean_axes(right)
  style.panel_label(right, "b", "Teacher")
  figure.legend(
    handles=[
      Line2D([], [], marker="o", lw=0, color="#52514e", label="Training distribution"),
      Line2D([], [], marker="o", lw=0, mfc="white", mec="#52514e", label="Reference"),
      Line2D([], [], color=style.INK, lw=1, label="Mean over seeds"),
    ],
    loc="outside upper center",
    ncol=3,
  )
  path = OUT / f"fig_seeds_{task}"
  write_csv(
    path.with_suffix(".csv"),
    points
    + [
      {"task": task, "variant": "Teacher", "metric": METRIC[task], **r} for r in curve
    ],
  )
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Per-seed results and teacher curve.")
  parser.add_argument("--task", choices=style.TASKS, action="append")
  for task in parser.parse_args(argv).task or style.TASKS:
    print(plot(task))


if __name__ == "__main__":
  main()
