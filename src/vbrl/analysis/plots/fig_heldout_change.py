from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import (
  HELD_OUT,
  INVALID,
  OUTCOME,
  mean_std,
  output,
  scene_label,
  signed,
  sim,
)

OUTPUT = output("behavior", "fig_heldout_change")
REFERENCE = "wood049"
GROUP_LABEL = {
  "lift_cube": "Cube Lifting\nsuccess",
  "push_t": "Push-T\nfinal overlap",
  "push_chain": "Chain Pushing\nfinal overlap",
}
CELL_CM = 0.68
LABEL_CM = 2.4
HEADER_CM = 2.4
LIMIT_STEP = 10
GROUP_GAP = 0.12


def changes(task: str) -> list[dict]:
  values = sim(task) if task in OUTCOME else []
  out = []
  for variant in style.MAIN_VARIANTS:
    reference = {
      r["run"]: float(r["value"])
      for r in values
      if (r["variant"], r["scene"], r["metric"]) == (variant, REFERENCE, OUTCOME[task])
    }
    for scene in HELD_OUT[task]:
      if (task, scene) in INVALID:
        paired = []
      else:
        paired = [
          100 * (float(r["value"]) - reference[r["run"]])
          for r in values
          if (r["variant"], r["scene"], r["metric"]) == (variant, scene, OUTCOME[task])
          and r["run"] in reference
        ]
      mean, std = mean_std(paired)
      out.append(
        {
          "task": task,
          "variant": variant,
          "scene": scene,
          "metric": OUTCOME.get(task, ""),
          "seeds": len(paired),
          "change_pp_mean": mean,
          "change_pp_std": std,
          "note": "held-out minus wood049 per seed, mean over seeds",
        }
      )
  return out


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.colors import TwoSlopeNorm

  plt = style.setup()
  table = [row for task in style.TASKS for row in changes(task)]
  present = [r for r in table if not np.isnan(r["change_pp_mean"])]
  variants = style.variants_for({r["variant"] for r in present}) or list(
    style.MAIN_VARIANTS
  )
  largest = max((abs(r["change_pp_mean"]) for r in present), default=LIMIT_STEP)
  limit = LIMIT_STEP * np.ceil(largest / LIMIT_STEP)
  norm = TwoSlopeNorm(0, -limit, limit)
  cmap = plt.get_cmap(style.CHANGE_CMAP)
  widths = [len(HELD_OUT[t]) for t in style.TASKS]
  figure = plt.figure(
    figsize=(
      (sum(widths) * CELL_CM + LABEL_CM + 1.2) * style.CM,
      (len(variants) * CELL_CM + HEADER_CM) * style.CM,
    ),
    layout="constrained",
  )
  axes = figure.subplots(
    1, len(style.TASKS), gridspec_kw={"width_ratios": widths, "wspace": GROUP_GAP}
  )
  for axis, task in zip(axes, style.TASKS, strict=True):
    scenes = HELD_OUT[task]
    grid = np.full((len(variants), len(scenes)), np.nan)
    for r in table:
      if r["task"] == task and r["variant"] in variants:
        grid[variants.index(r["variant"]), scenes.index(r["scene"])] = r[
          "change_pp_mean"
        ]
    image = axis.imshow(
      np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect="equal"
    )
    for (i, j), value in np.ndenumerate(grid):
      if not np.isnan(value):
        axis.text(
          j,
          i,
          signed(value),
          ha="center",
          va="center",
          color=style.text_color(cmap(norm(value))),
        )
    axis.set_xticks(
      range(len(scenes)),
      [scene_label(task, s) for s in scenes],
      rotation=45,
      ha="right",
      rotation_mode="anchor",
    )
    axis.set_yticks(range(len(variants)), [style.VARIANTS[v].name for v in variants])
    axis.tick_params(length=0, labelleft=axis is axes[0])
    axis.set_title(GROUP_LABEL[task], fontsize=style.TICK_SIZE, pad=4)
    for spine in axis.spines.values():
      spine.set_visible(False)
    axis.set_xticks(np.arange(len(scenes) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(variants) + 1) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linewidth=1.2)
    axis.tick_params(which="minor", length=0)
    axis.set_facecolor(style.GRID_COLOR)
  bar = figure.colorbar(image, ax=list(axes), shrink=0.6, aspect=14, pad=0.01)
  bar.set_label("Change vs. reference (pp)")
  bar.outline.set_visible(False)
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Held-out scenes minus reference.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
