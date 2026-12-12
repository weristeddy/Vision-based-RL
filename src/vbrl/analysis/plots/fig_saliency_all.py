from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plot_style import TASKS
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.saliency_common import (
  SALIENCY_CMAP,
  blank,
  load,
  overlay,
  scale,
)

PAIRS = 4
LABEL_CM = 2.5
BAR_CM = 1.5
HEADER_CM = 0.9
PAIR_GAP_CM = 0.2
IMAGE_GAP_CM = 0.05


def near_pairs(task: str, count: int) -> list[int]:
  from vbrl.analysis.dataset import folder, probe_targets
  from vbrl.analysis.pairs import States

  real = np.load(folder(task) / "real.npz")
  states = States(real["joints"], real["objects"], real["goals"])
  if task == "lift_cube":
    distance = np.linalg.norm(probe_targets(task, states)["cube_gripper"], axis=1)
  else:
    from vbrl.analysis.pairs import gripper_centres

    tips = gripper_centres(states.joints)[0][:, :2]
    distance = np.linalg.norm(tips - np.asarray(states.objects)[:, :2], axis=1)
  chosen, trials = [], set()
  for k in np.argsort(distance):
    if real["trial"][k] not in trials:
      chosen.append(int(k))
      trials.add(real["trial"][k])
    if len(chosen) == count:
      break
  return sorted(chosen)


def plot(task: str, pairs_shown: list[int]) -> Any:
  import matplotlib as mpl

  plt = style.setup()
  pairs, maps = load(task)
  variants = style.variants_for(maps, appendix=True)
  columns = 2 * len(pairs_shown)
  gaps = (len(pairs_shown) - 1) * PAIR_GAP_CM + len(pairs_shown) * IMAGE_GAP_CM
  panel = (style.FULL_WIDTH / style.CM - LABEL_CM - BAR_CM - gaps) / columns
  width = style.FULL_WIDTH / style.CM
  height = len(variants) * (panel + IMAGE_GAP_CM) + HEADER_CM
  figure = plt.figure(figsize=(style.FULL_WIDTH, height * style.CM))
  axes = np.empty((len(variants), columns), dtype=object)
  for i in range(len(variants)):
    for col in range(columns):
      left = (
        LABEL_CM + col * panel + (col // 2) * PAIR_GAP_CM + (col % 2) * IMAGE_GAP_CM
      )
      bottom = height - HEADER_CM - (i + 1) * panel - i * IMAGE_GAP_CM
      axes[i, col] = figure.add_axes(
        (left / width, bottom / height, panel / width, panel / height)
      )
  table = []
  for i, variant in enumerate(variants):
    shown = [maps[variant][s][k] for k in pairs_shown for s in ("real_sim", "real")]
    top = scale(shown)
    for j, k in enumerate(pairs_shown):
      for c, (key, image, name) in enumerate(
        (("real_sim", "sim_image", "twin"), ("real", "real_image", "real"))
      ):
        axis = axes[i, 2 * j + c]
        axis.imshow(overlay(pairs[image][k], maps[variant][key][k], top))
        blank(axis)
        if i == 0:
          axis.set_title(name.capitalize(), fontsize=style.TICK_SIZE, pad=2)
          if c == 0:
            axis.annotate(
              f"Pair {k}",
              (1.0, 1.0),
              xycoords="axes fraction",
              xytext=(0, 13),
              textcoords="offset points",
              ha="center",
              fontsize=style.TICK_SIZE,
            )
        table.append(
          {
            "task": task,
            "variant": variant,
            "pair": k,
            "image": name,
            "trial": str(pairs["trial"][k]),
            "step": int(pairs["step"][k]),
            "scale": top,
            "normalization": "map / 99th percentile of the variant's shown maps",
          }
        )
    axes[i, 0].set_ylabel(
      style.VARIANTS[variant].name, rotation=0, ha="right", va="center"
    )
  norm = mpl.colors.Normalize(0, 1)
  bar_axis = figure.add_axes(
    (
      (width - BAR_CM + 0.25) / width,
      (height - HEADER_CM - len(variants) * panel) / height,
      0.2 / width,
      len(variants) * panel / height,
    )
  )
  bar = figure.colorbar(mpl.cm.ScalarMappable(norm, SALIENCY_CMAP), cax=bar_axis)
  bar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
  bar.set_label("HiResCAM (normalized)")
  bar.outline.set_visible(False)
  path = output("features/hirescam", f"fig_saliency_all_{task}")
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="HiResCAM of every variant (appendix).")
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--pairs", type=int, default=PAIRS)
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    if (style.ANALYSIS / task / "hirescam" / "pairs.npz").is_file():
      print(plot(task, near_pairs(task, args.pairs)))


if __name__ == "__main__":
  main()
