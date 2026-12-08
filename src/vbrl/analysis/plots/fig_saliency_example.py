from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.saliency_common import (
  SALIENCY_CMAP,
  blank,
  load,
  overlay,
  scale,
)

OUTPUT = output("features/hirescam", "fig_saliency_example")
# High Jaccard on both images, the mask clear of the image border, the object large:
# Lift-Cube the best pair overall; Push-T a frame where gripper, T and goal tape are
# still apart (>= 15 px), so each shows on its own.
PAIRS = ("lift_cube:CompactVit-Svea:44", "push_t:CompactVit-Svea:3162")
IMAGES = (
  ("real_sim", "sim_image", "sim_twin", "Sim"),
  ("real", "real_image", "real", "Real"),
)
COLUMNS = ("Input image", "HiResCAM", "Top pixels vs. mask")
# Overlap colors: both, salient only, mask only.
BOTH, SALIENT, MASK = "#2a9d8f", "#e76f51", "#8ecae6"
PANEL_CM = 4.3


def agreement(image: Any, heat: Any, mask: Any) -> tuple[Any, float]:
  from matplotlib.colors import to_rgb

  mask = mask.astype(bool)
  # As gradcam.jaccard: as many top pixels as the mask has.
  ranks = np.asarray(heat, dtype=np.float32).ravel().argsort()[::-1].argsort()
  top = (ranks < mask.sum()).reshape(mask.shape)
  gray = np.asarray(image, dtype=np.float32)
  if gray.shape[0] == 3:
    gray = gray.transpose(1, 2, 0)
  out = np.repeat(gray.mean(-1, keepdims=True) / 255.0, 3, -1) * 0.55 + 0.4
  for region, color in (
    (top & mask, BOTH),
    (top & ~mask, SALIENT),
    (~top & mask, MASK),
  ):
    out[region] = to_rgb(color)
  return out, float((top & mask).sum() / max((top | mask).sum(), 1))


def plot(chosen: list[tuple[str, str, int]]) -> Any:
  import matplotlib as mpl
  from matplotlib.patches import Patch

  plt = style.setup()
  rows = len(chosen) * len(IMAGES)
  figure, axes = plt.subplots(
    rows,
    len(COLUMNS),
    figsize=(style.FULL_WIDTH, (rows * PANEL_CM + 1.4) * style.CM),
    squeeze=False,
    layout="constrained",
  )
  figure.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)
  table = []
  for t, (task, variant, pair) in enumerate(chosen):
    pairs, maps = load(task)
    top = scale([maps[variant][key][pair] for key, _, _, _ in IMAGES])
    for i, (key, image, kind, label) in enumerate(IMAGES):
      row = t * len(IMAGES) + i
      picture = pairs[image][pair]
      heat = maps[variant][key][pair]
      shown, value = agreement(picture, heat, pairs["mask"][pair])
      rgb = picture.transpose(1, 2, 0) if picture.shape[0] == 3 else picture
      axes[row, 0].imshow(rgb)
      axes[row, 1].imshow(overlay(picture, heat, top))
      axes[row, 2].imshow(shown)
      axes[row, 2].text(
        0.03,
        0.95,
        f"Jaccard {value:.2f}",
        transform=axes[row, 2].transAxes,
        va="top",
        fontsize=style.TICK_SIZE,
        color="white",
        bbox={"facecolor": style.INK, "alpha": 0.6, "lw": 0, "pad": 1.5},
      )
      for axis in axes[row]:
        blank(axis)
      axes[row, 0].set_ylabel(f"{style.TASKS[task].name}\n{label}")
      table.append(
        {
          "task": task,
          "variant": variant,
          "pair": pair,
          "image": kind,
          "trial": str(pairs["trial"][pair]),
          "step": int(pairs["step"][pair]),
          "jaccard": value,
          "mask_pixels": int(pairs["mask"][pair].sum()),
        }
      )
  for column, title in enumerate(COLUMNS):
    axes[0, column].set_title(title, fontsize=style.LABEL_SIZE, pad=3)
  bar = figure.colorbar(
    mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), SALIENCY_CMAP),
    ax=axes[:, 1].tolist(),
    location="bottom",
    shrink=0.9,
    aspect=25,
    pad=0.01,
  )
  bar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
  bar.set_label("HiResCAM (normalized)", labelpad=2)
  bar.ax.xaxis.set_label_position("top")
  bar.outline.set_visible(False)
  figure.legend(
    handles=[
      Patch(color=BOTH, label="salient and task-relevant"),
      Patch(color=SALIENT, label="salient, not task-relevant"),
      Patch(color=MASK, label="task-relevant, not salient"),
    ],
    loc="outside lower center",
    ncol=3,
  )
  write_csv(OUTPUT.with_suffix(".csv"), table)
  return style.save(figure, OUTPUT)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Input, HiResCAM and its overlap with the task-relevant mask."
  )
  parser.add_argument(
    "--pairs", nargs="+", default=list(PAIRS), help="TASK:VARIANT:PAIR"
  )
  args = parser.parse_args(argv)
  chosen = [(t, v, int(p)) for t, v, p in (item.split(":") for item in args.pairs)]
  print(plot(chosen))


if __name__ == "__main__":
  main()
