from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv
from vbrl.analysis.plots.common import output

OUTPUT = output("behavior", "fig_sim_vs_real")
HEIGHT_CM = 6.0
BAR_WIDTH = 0.38
SIM_ALPHA = 0.45


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.colors import to_rgba
  from matplotlib.patches import Patch

  plt = style.setup()
  rows = read_csv(OUT / "table_main.csv")
  figure, axes = plt.subplots(
    1,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table = []
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    mine = [r for r in rows if r["task"] == task and r["variant"] in style.VARIANTS]
    variants = style.variants_for({r["variant"] for r in mine})
    for x, variant in enumerate(variants):
      row = next(r for r in mine if r["variant"] == variant)
      color = style.VARIANTS[variant].color
      sim, std = float(row["sim_success_mean"]), float(row["sim_success_std"])
      axis.bar(x - BAR_WIDTH / 2, sim, BAR_WIDTH, color=to_rgba(color, SIM_ALPHA), lw=0)
      axis.errorbar(x - BAR_WIDTH / 2, sim, std, color=style.INK, lw=0.6, capsize=1)
      real = ""
      if row["real_trials"]:
        real = 100 * int(row["real_successes"]) / int(row["real_trials"])
        axis.bar(x + BAR_WIDTH / 2, real, BAR_WIDTH, color=color, lw=0)
        axis.text(
          x + BAR_WIDTH / 2,
          real + 1.5,
          f"{row['real_successes']}/{row['real_trials']}",
          ha="center",
          va="bottom",
          rotation=90,
          fontsize=style.TICK_SIZE - 1,
          color=style.INK,
        )
      table.append(
        {
          "task": task,
          "variant": variant,
          "sim_success_mean": sim,
          "sim_success_std": std,
          "real_success": real,
          "real_trials": row["real_trials"],
          "spread": "sim: std over 3 seeds",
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
    axis.set_ylim(0, 118)
    axis.set_yticks(range(0, 101, 20))
    style.panel_label(axis, letter, style.TASKS[task].name)
    style.clean_axes(axis)
    axis.yaxis.set_tick_params(labelleft=True)
  axes[0].set_ylabel("Success rate (%)")
  for axis in axes:
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
      label.set(ha="right", rotation_mode="anchor")
  figure.legend(
    handles=[
      Patch(color=to_rgba("#52514e", SIM_ALPHA), label=r"Simulation ($\pm$ std)"),
      Patch(color="#52514e", label="Real robot (15 trials)"),
    ],
    loc="outside upper center",
    ncol=2,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Simulation against real success.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
