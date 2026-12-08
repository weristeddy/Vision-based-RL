from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import (
  HELD_OUT,
  OUTCOME,
  OUTCOME_LABEL,
  mean_std,
  output,
  scene_label,
  seeds,
  sim,
)

CELL_W_CM = 1.25
CELL_H_CM = 0.8
LABEL_CM = 2.6
HEADER_CM = 2.2


def cells(task: str) -> tuple[list[str], list[str], list[dict]]:
  values = sim(task)
  scenes = ["training", "wood049", *HELD_OUT[task]]
  variants = [
    *style.variants_for({r["variant"] for r in values}, appendix=True),
    "Teacher",
  ]
  table = []
  for variant in variants:
    for scene in scenes:
      found = seeds(values, variant, scene, OUTCOME[task])
      mean, std = mean_std(found)
      table.append(
        {
          "task": task,
          "variant": variant,
          "scene": scene,
          "metric": OUTCOME[task],
          "seeds": len(found),
          "mean": 100 * mean,
          "std": 100 * std,
          "spread": "std over seeds",
        }
      )
  return variants, scenes, table


def plot(task: str) -> Any:
  plt = style.setup()
  variants, scenes, table = cells(task)
  grid = np.array([r["mean"] for r in table]).reshape(len(variants), len(scenes))
  spread = np.array([r["std"] for r in table]).reshape(grid.shape)
  cmap = plt.get_cmap(style.VALUE_CMAP)
  figure, axis = plt.subplots(
    figsize=(
      (len(scenes) * CELL_W_CM + LABEL_CM + 1.6) * style.CM,
      (len(variants) * CELL_H_CM + HEADER_CM) * style.CM,
    ),
    layout="constrained",
  )
  image = axis.imshow(
    np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=100, aspect="auto"
  )
  for (i, j), value in np.ndenumerate(grid):
    if np.isnan(value):
      continue
    text = (
      f"{value:.0f}"
      if spread[i, j] == 0 or np.isnan(spread[i, j])
      else (f"{value:.0f}" + r"$\,\pm\,$" + f"{spread[i, j]:.0f}")
    )
    axis.text(
      j, i, text, ha="center", va="center", color=style.text_color(cmap(value / 100))
    )
  names = ["Teacher" if v == "Teacher" else style.VARIANTS[v].name for v in variants]
  axis.set_xticks(
    range(len(scenes)),
    [scene_label(task, s) for s in scenes],
    rotation=45,
    ha="right",
    rotation_mode="anchor",
  )
  axis.set_yticks(range(len(variants)), names)
  axis.tick_params(length=0)
  for spine in axis.spines.values():
    spine.set_visible(False)
  axis.set_xticks(np.arange(len(scenes) + 1) - 0.5, minor=True)
  axis.set_yticks(np.arange(len(variants) + 1) - 0.5, minor=True)
  axis.grid(which="minor", color="white", linewidth=1.2)
  axis.tick_params(which="minor", length=0)
  axis.set_facecolor(style.GRID_COLOR)
  bar = figure.colorbar(image, ax=axis, shrink=0.7, aspect=14, pad=0.01)
  bar.set_label(OUTCOME_LABEL[task])
  bar.outline.set_visible(False)
  path = output("behavior", f"fig_heldout_absolute_{task}")
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Absolute values per scene (appendix).")
  parser.add_argument("--task", choices=sorted(OUTCOME), action="append")
  for task in parser.parse_args(argv).task or sorted(OUTCOME):
    print(plot(task))


if __name__ == "__main__":
  main()
