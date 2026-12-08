from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import INVALID, OUTCOME, OUTCOME_LABEL, output, sweeps

SCENES = {"object": "object_color_sweep", "goal": "goal_color_sweep"}
COLUMNS = 4
HEIGHT_CM = 8.6
HUE_NAMES = ("red", "yellow", "green", "cyan", "blue", "magenta", "gray")
# Chart cells (hue column, shade from the darkest) of the training colors:
# the object's dark red and the goal marker's dark green.
OBJECT_CELL = (0, 2)
GOAL_CELL = (5, 1)
BOX_WIDTH = 1.1


def as_chart(values: Any) -> Any:
  from vbrl.scenes.presets import COLOUR_SWEEP_HUES, COLOUR_SWEEP_SHADES

  values = np.asarray(values)
  grid = values.reshape(COLOUR_SWEEP_HUES + 1, COLOUR_SWEEP_SHADES, *values.shape[1:])
  return grid.swapaxes(0, 1)[::-1]


def table(task: str, scene: str) -> tuple[list[str], list[dict]]:
  from vbrl.scenes.presets import COLOUR_SWEEP_SHADES, colour_sweep_rgb

  rows = [
    r for r in sweeps(task) if r["scene"] == scene and r["metric"] == OUTCOME[task]
  ]
  variants = style.variants_for({r["variant"] for r in rows})
  out = []
  for variant in variants:
    per_colour: dict[int, list[float]] = {}
    for r in rows:
      if r["variant"] == variant:
        per_colour.setdefault(int(r["colour"]), []).append(100 * float(r["value"]))
    for colour, values in sorted(per_colour.items()):
      hue, shade = divmod(colour, COLOUR_SWEEP_SHADES)
      out.append(
        {
          "task": task,
          "scene": scene,
          "variant": variant,
          "colour": colour,
          "hue_column": hue,
          "shade": shade,
          "rgb": " ".join(f"{c:.3f}" for c in colour_sweep_rgb(colour)),
          "seeds": len(values),
          "mean": float(np.mean(values)),
          "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
          "episodes_per_colour_and_seed": 2,
        }
      )
  return variants, out


def _frame(axis: Any, boxes: list, bottom: bool, left: bool) -> None:
  from matplotlib.patches import Rectangle

  from vbrl.scenes.presets import COLOUR_SWEEP_HUES, COLOUR_SWEEP_SHADES

  ticks = [COLOUR_SWEEP_HUES * f for f in (0, 1 / 6, 1 / 3, 1 / 2, 2 / 3, 5 / 6, 1)]
  axis.set_xticks(
    ticks, HUE_NAMES if bottom else [], rotation=45, ha="right", rotation_mode="anchor"
  )
  axis.set_yticks([0, COLOUR_SWEEP_SHADES - 1], ["light", "dark"] if left else [])
  axis.tick_params(length=0)
  for spine in axis.spines.values():
    spine.set_visible(False)
  for (column, shade), dash in boxes:
    corner = (column - 0.5, COLOUR_SWEEP_SHADES - 1 - shade - 0.5)
    for color, width, line in (
      ("white", BOX_WIDTH + 1.4, "solid"),
      (style.INK, BOX_WIDTH, dash),
    ):
      axis.add_patch(
        Rectangle(corner, 1, 1, fill=False, edgecolor=color, lw=width, ls=line)
      )


def plot(task: str, which: str) -> Any:
  from vbrl.scenes.presets import COLOUR_SWEEP_COLOURS, colour_sweep_rgb

  scene = SCENES[which]
  variants, rows = table(task, scene)
  if not rows or (task, scene) in INVALID:
    return None
  plt = style.setup()
  boxes = [(OBJECT_CELL, "solid")]
  if task != "lift_cube":
    boxes.append((GOAL_CELL, (0, (2, 1.5))))
  lines = -(-(len(variants) + 1) // COLUMNS)
  figure, axes = plt.subplots(
    lines,
    COLUMNS,
    figsize=(style.FULL_WIDTH, HEIGHT_CM * lines / 2 * style.CM),
    layout="constrained",
    squeeze=False,
  )
  flat = axes.ravel()
  chart = as_chart([colour_sweep_rgb(k) for k in range(COLOUR_SWEEP_COLOURS)])
  flat[0].imshow(chart, aspect="equal")
  flat[0].set_title("Test colors", fontsize=style.TICK_SIZE, pad=3)
  image = None
  for axis, variant in zip(flat[1:], variants, strict=False):
    values = [r["mean"] for r in rows if r["variant"] == variant]
    image = axis.imshow(
      as_chart(values), cmap=style.SWEEP_CMAP, vmin=0, vmax=100, aspect="equal"
    )
    axis.set_title(style.VARIANTS[variant].name, fontsize=style.TICK_SIZE, pad=3)
  for k, axis in enumerate(flat):
    if k > len(variants):
      axis.set_visible(False)
      continue
    row, column = divmod(k, COLUMNS)
    below = k + COLUMNS > len(variants)
    _frame(axis, boxes, bottom=below or row == lines - 1, left=column == 0)
  bar = figure.colorbar(image, ax=list(flat), shrink=0.6, aspect=20, pad=0.01)
  bar.set_label(OUTCOME_LABEL[task])
  bar.outline.set_visible(False)
  path = output("behavior", f"fig_color_grid_{task}_{which}")
  write_csv(path.with_suffix(".csv"), rows)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Per-color outcome of the sweeps.")
  parser.add_argument("--task", choices=sorted(OUTCOME), action="append")
  for task in parser.parse_args(argv).task or sorted(OUTCOME):
    for which in SCENES:
      result = plot(task, which)
      print(result or f"{task} {which}: no valid sweep")


if __name__ == "__main__":
  main()
