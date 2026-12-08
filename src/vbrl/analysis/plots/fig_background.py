from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.mechanism import OUT
from vbrl.analysis.plots.common import output

OUTPUT = output("features/mechanism", "fig_background")
HEIGHT_CM = 7.0
WIDTH = 0.38
# Shares of D_real; features are not additive, so the two need not sum to one.
PARTS = (
  ("D_foreground / D_real", "Real foreground", 1.0),
  ("D_background / D_real", "Real background", 0.4),
)


def rows(task: str) -> list[dict]:
  path = OUT / f"background_{task}.csv"
  return read_csv(path) if path.is_file() else []


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  plt = style.setup()
  figure, axes = plt.subplots(
    1,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table = []
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    data = rows(task)
    variants = style.variants_for({r["variant"] for r in data})
    for x, variant in enumerate(variants):
      spec = style.VARIANTS[variant]
      found = {r["measure"]: r for r in data if r["variant"] == variant}
      shares = []
      for k, (measure, _, alpha) in enumerate(PARTS):
        row = found[measure]
        mean, low, high = (float(row[c]) for c in ("mean", "ci_low", "ci_high"))
        offset = (k - 0.5) * WIDTH
        axis.bar(x + offset, mean, WIDTH, color=spec.color, alpha=alpha, lw=0)
        axis.plot([x + offset] * 2, [low, high], color=style.AXIS_COLOR, lw=0.7)
        shares.append(mean)
        table.append(
          {
            "task": task,
            "variant": variant,
            "measure": measure,
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
          }
        )
      axis.plot([x - WIDTH, x + WIDTH], [sum(shares)] * 2, color=style.INK, lw=1.0)
      table.append(
        {
          "task": task,
          "variant": variant,
          "measure": "sum of shares",
          "mean": sum(shares),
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
      Patch(
        color=grey, alpha=PARTS[0][2], label="Real foreground on rendered background"
      ),
      Patch(color=grey, alpha=PARTS[1][2], label="Real background"),
      Line2D([], [], color=style.INK, lw=1.0, label="Sum"),
    ],
    loc="outside upper center",
    ncol=3,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Foreground and background shares of the real feature shift."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
