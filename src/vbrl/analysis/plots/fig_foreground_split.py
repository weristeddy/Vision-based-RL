from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.mechanism import OUT
from vbrl.analysis.plots.common import output

OUTPUT = output("features/mechanism", "fig_foreground_split")
HEIGHT_CM = 7.0
WIDTH = 0.26
# (part, label, alpha, hatch); each part of the real frame alone on the twin.
PARTS = (
  ("arm", "Arm and gripper", 1.0, ""),
  ("cables", "Cables", 0.55, "////"),
  ("object_goal", "Object and goal", 0.3, ""),
)
MEASURE = "D_part / D_real"


def rows(task: str) -> list[dict]:
  path = OUT / f"split_{task}.csv"
  return read_csv(path) if path.is_file() else []


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  plt = style.setup()
  plt.rcParams["hatch.linewidth"] = 0.6
  figure, axes = plt.subplots(
    1,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table = []
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    data = [r for r in rows(task) if r["measure"] == MEASURE]
    variants = style.variants_for({r["variant"] for r in data})
    for x, variant in enumerate(variants):
      spec = style.VARIANTS[variant]
      found = {r["part"]: r for r in data if r["variant"] == variant}
      for k, (part, _, alpha, hatch) in enumerate(PARTS):
        row = found[part]
        mean, low, high = (float(row[c]) for c in ("mean", "ci_low", "ci_high"))
        offset = (k - 1) * WIDTH
        axis.bar(
          x + offset,
          mean,
          WIDTH,
          color=spec.color,
          alpha=alpha,
          hatch=hatch,
          edgecolor="white" if hatch else "none",
          lw=0,
        )
        axis.plot([x + offset] * 2, [low, high], color=style.AXIS_COLOR, lw=0.7)
        table.append(
          {
            "task": task,
            "variant": variant,
            "part": part,
            "measure": MEASURE,
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
          }
        )
      whole = float(found["all"]["mean"])
      axis.plot(
        [x - 1.5 * WIDTH, x + 1.5 * WIDTH], [whole] * 2, color=style.INK, lw=1.0
      )
      table.append(
        {
          "task": task,
          "variant": variant,
          "part": "all",
          "measure": MEASURE,
          "mean": whole,
        }
      )
    axis.axhline(1, color="#8a8984", lw=0.7, ls=(0, (4, 2.5)), zorder=1)
    style.clean_axes(axis)
    style.panel_label(axis, letter, style.TASKS[task].name)
    axis.set_xticks(range(len(variants)), [style.VARIANTS[v].name for v in variants])
    axis.tick_params(axis="x", length=0, labelrotation=45)
    for label in axis.get_xticklabels():
      label.set(ha="right", rotation_mode="anchor")
    axis.yaxis.set_tick_params(labelleft=True)
  axes[0].set_ylabel(r"Share of $D_\mathrm{real}$")
  grey = "#52514e"
  figure.legend(
    handles=[
      *(
        Patch(facecolor=grey, alpha=a, hatch=h, edgecolor="white", label=n)
        for _, n, a, h in PARTS
      ),
      Line2D([], [], color=style.INK, lw=1.0, label="All three"),
    ],
    loc="outside upper center",
    ncol=4,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Share of the real feature shift per part of the real foreground."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
