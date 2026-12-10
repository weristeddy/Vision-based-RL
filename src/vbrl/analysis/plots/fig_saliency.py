from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS
from vbrl.analysis.plots.saliency_common import (
  SALIENCY_CMAP,
  blank,
  load,
  overlay,
  scale,
)

OUTPUT = output("features/hirescam", "fig_saliency")
BORDER_PX = 4
APART_PX = 6
# Each part at least this fraction of its median size over the pairs.
MIN_SIZE = 0.75
CNN, VIT = "NatureCnn-FlattenRelu", "CompactVit-Svea"
VARIANTS = (CNN, VIT)
IMAGES = (
  ("real_sim", "sim_image", "sim_twin", "Twin"),
  ("real", "real_image", "real", "Real"),
)
# Overlap colors: both, salient only, mask only.
BOTH, SALIENT, MASK = "#2a9d8f", "#e76f51", "#8ecae6"
LEFT_CM, RIGHT_CM, TOP_CM, BOTTOM_CM = 1.5, 1.5, 1.05, 0.9
COLUMN_GAP_CM, GROUP_GAP_CM, ROW_GAP_CM, IMAGE_GAP_CM = 0.06, 0.3, 0.06, 0.22


def jaccard(task: str) -> Any:
  import pandas as pd

  path = output("features/hirescam", f"jaccard_per_image_{task}.csv.gz")
  frame = pd.read_csv(path)
  frame = frame[frame["variant"].isin(VARIANTS)]
  table = frame.pivot_table(
    index="pair", columns=["variant", "image"], values="jaccard"
  )
  return table.dropna()


def separated(task: str) -> Any:
  # Object, goal (not in the wrist camera's view) and gripper each visible, object
  # and goal clear of the image border, and the parts at least APART_PX apart.
  import cv2

  twin = np.load(folder(task) / "real_sim.npz")
  parts = ["object_masks", "robot_masks"] + (
    ["goal_masks"] if task != "lift_cube" else []
  )
  masks = {name: twin[name].astype(bool) for name in parts}
  kernel = np.ones((2 * APART_PX + 1,) * 2, np.uint8)
  keep = np.ones(len(masks["object_masks"]), bool)
  for name, mask in masks.items():
    pixels = mask.sum((1, 2))
    keep &= pixels >= np.median(pixels) * MIN_SIZE
    if name != "robot_masks":
      edge = mask.copy()
      edge[:, BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX] = False
      keep &= ~edge.any((1, 2))
  for k in np.flatnonzero(keep):
    grown = [cv2.dilate(m[k].astype(np.uint8), kernel) > 0 for m in masks.values()]
    for a in range(len(grown)):
      for b in range(a + 1, len(grown)):
        if (grown[a] & list(masks.values())[b][k]).any():
          keep[k] = False
  return keep


def illustrative_pair(task: str) -> tuple[int, dict[str, float]]:
  # Chosen to illustrate, not typical: the Scratch CNN's Jaccard drops most from
  # twin to real while the Scratch ViT's stays high on both.
  table = jaccard(task)
  means = {
    v: float((table[(v, "real")] - table[(v, "sim_twin")]).mean()) for v in VARIANTS
  }
  clear = np.flatnonzero(separated(task))
  table = table[table.index.isin(clear)]
  drop = table[(CNN, "sim_twin")] - table[(CNN, "real")]
  vit = np.minimum(table[(VIT, "sim_twin")], table[(VIT, "real")])
  k = int((drop + vit).idxmax())
  return k, means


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


def _corner(axis: Any, text: str) -> None:
  axis.text(
    0.04,
    0.96,
    text,
    transform=axis.transAxes,
    ha="left",
    va="top",
    color="white",
    fontsize=style.TICK_SIZE,
    bbox={"facecolor": style.INK, "alpha": 0.6, "lw": 0, "pad": 1.2},
  )


def plot() -> Any:
  import matplotlib as mpl
  from matplotlib.patches import Patch

  plt = style.setup()
  tasks = [t for t in style.TASKS if t in FEATURE_TASKS]
  width = style.FULL_WIDTH / style.CM
  columns = len(tasks) * len(VARIANTS)
  gaps = (len(tasks) - 1) * GROUP_GAP_CM + len(tasks) * (
    len(VARIANTS) - 1
  ) * COLUMN_GAP_CM
  side = (width - LEFT_CM - RIGHT_CM - gaps) / columns
  rows = 2 * len(IMAGES)
  height = (
    TOP_CM
    + BOTTOM_CM
    + rows * side
    + len(IMAGES) * ROW_GAP_CM
    + (len(IMAGES) - 1) * IMAGE_GAP_CM
  )
  figure = plt.figure(figsize=(width * style.CM, height * style.CM))

  def row_y(image: int, kind: int) -> float:
    above = image * (2 * side + ROW_GAP_CM + IMAGE_GAP_CM) + kind * (side + ROW_GAP_CM)
    return height - TOP_CM - above - side

  table = []
  x = LEFT_CM
  for task in tasks:
    pairs, maps = load(task)
    k, means = illustrative_pair(task)
    mask = pairs["mask"][k]
    group_left = x
    for variant in VARIANTS:
      top = scale([maps[variant][key][k] for key, _, _, _ in IMAGES])
      for i, (key, image, kind, label) in enumerate(IMAGES):
        picture, heat = pairs[image][k], maps[variant][key][k]
        shown, value = agreement(picture, heat, mask)
        for j, panel in enumerate((overlay(picture, heat, top), shown)):
          axis = figure.add_axes(
            (x / width, row_y(i, j) / height, side / width, side / height)
          )
          blank(axis)
          axis.imshow(panel)
          if j == 1:
            _corner(axis, f"{value:.2f}")
          if i == 0 and j == 0:
            axis.set_title(
              style.VARIANTS[variant].name, fontsize=style.TICK_SIZE, pad=2
            )
          if x == LEFT_CM:
            axis.set_ylabel(f"{label}\n" + ("HiResCAM" if j == 0 else "vs. mask"))
        table.append(
          {
            "task": task,
            "variant": variant,
            "pair": k,
            "image": kind,
            "trial": str(pairs["trial"][k]),
            "step": int(pairs["step"][k]),
            "jaccard": value,
            "task_mean_jaccard_change": means[variant],
            "mask_pixels": int(mask.sum()),
            "scale": top,
            "note": "pair chosen to illustrate (largest Scratch CNN drop plus "
            "lowest Scratch ViT value), not typical; maps normalized per task and "
            "variant",
          }
        )
      x += side + COLUMN_GAP_CM
    x += GROUP_GAP_CM - COLUMN_GAP_CM
    figure.text(
      (group_left + x - GROUP_GAP_CM) / 2 / width,
      1 - 0.2 / height,
      style.TASKS[task].name,
      ha="center",
      va="top",
      fontsize=style.LABEL_SIZE,
    )
  bar_axis = figure.add_axes(
    (
      (width - RIGHT_CM + 0.25) / width,
      row_y(len(IMAGES) - 1, 1) / height,
      0.16 / width,
      (row_y(0, 0) + side - row_y(len(IMAGES) - 1, 1)) / height,
    )
  )
  bar = figure.colorbar(
    mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), SALIENCY_CMAP), cax=bar_axis
  )
  bar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
  bar.set_label("HiResCAM (normalized)")
  bar.outline.set_visible(False)
  figure.legend(
    handles=[
      Patch(color=BOTH, label="salient and task-relevant"),
      Patch(color=SALIENT, label="salient, not task-relevant"),
      Patch(color=MASK, label="task-relevant, not salient"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.0),
    ncol=3,
    frameon=False,
  )
  write_csv(OUTPUT.with_suffix(".csv"), table)
  return style.save(figure, OUTPUT)


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="HiResCAM and its overlap with the task-relevant mask, Scratch CNN "
    "and ViT, one pair per task."
  ).parse_args(argv)
  print(plot())


if __name__ == "__main__":
  main()
