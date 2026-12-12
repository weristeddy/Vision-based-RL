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
  overlay,
  scale,
)

OUTPUT = output("features/hirescam", "fig_saliency")
# Chosen by eye among the real frames where object, goal and gripper are fully
# visible and at least 6 px apart, ranked by Jaccard + map mass inside the mask
# (+ half the goal's salient share): a high Jaccard and a compact map.
PAIRS = {
  "lift_cube": ("goal3/R3MResNet50-Global/run5", 20),
  "push_t": ("goal3/CompactVit-Svea/run4", 20),
  "push_chain": ("goal1/NatureCnn-FlattenRelu/run3", 410),
}
VIT = "CompactVit-Svea"
PANELS = ("HiResCAM", "Top pixels vs. mask")
# Overlap colors: both, salient only, mask only.
BOTH, SALIENT, MASK = "#2a9d8f", "#e76f51", "#8ecae6"
LEFT_CM, RIGHT_CM, TOP_CM, BOTTOM_CM = 0.5, 1.5, 0.6, 0.9
COLUMN_GAP_CM, ROW_GAP_CM = 0.12, 0.08


def jaccard(task: str) -> Any:
  import pandas as pd

  path = output("features/hirescam", f"jaccard_per_image_{task}.csv.gz")
  frame = pd.read_csv(path)
  frame = frame[frame["variant"] == VIT]
  table = frame.pivot_table(
    index="pair", columns=["variant", "image"], values="jaccard"
  )
  return table.dropna()


def goal_share(heat: Any, mask: Any, goal: Any) -> float:
  ranks = np.asarray(heat, dtype=np.float32).ravel().argsort()[::-1].argsort()
  top = (ranks < mask.sum()).reshape(mask.shape)
  return float((top & goal).sum() / max(goal.sum(), 1))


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
  side = (width - LEFT_CM - RIGHT_CM - (len(tasks) - 1) * COLUMN_GAP_CM) / len(tasks)
  height = TOP_CM + BOTTOM_CM + len(PANELS) * side + (len(PANELS) - 1) * ROW_GAP_CM
  figure = plt.figure(figsize=(width * style.CM, height * style.CM))
  table = []
  for c, task in enumerate(tasks):
    mean = float(jaccard(task)[(VIT, "real")].mean())
    root = style.ANALYSIS / task / "hirescam"
    pairs = np.load(root / "pairs.npz")
    trial, step = PAIRS[task]
    k = int(np.flatnonzero((pairs["trial"] == trial) & (pairs["step"] == step))[0])
    mask, picture = pairs["mask"][k], pairs["real_image"][k]
    heat = np.load(root / f"{VIT}.npz")["real"][k].astype(np.float32)
    shown, value = agreement(picture, heat, mask)
    x = LEFT_CM + c * (side + COLUMN_GAP_CM)
    for r, panel in enumerate((overlay(picture, heat, scale([heat])), shown)):
      y = height - TOP_CM - (r + 1) * side - r * ROW_GAP_CM
      axis = figure.add_axes((x / width, y / height, side / width, side / height))
      blank(axis)
      axis.imshow(panel)
      if r == 1:
        _corner(axis, f"{value:.2f}")
      if r == 0:
        axis.set_title(style.TASKS[task].name, fontsize=style.LABEL_SIZE, pad=3)
      if c == 0:
        axis.set_ylabel(PANELS[r])
    row = {
      "task": task,
      "variant": VIT,
      "pair": k,
      "image": "real",
      "trial": str(pairs["trial"][k]),
      "step": int(pairs["step"][k]),
      "jaccard": value,
      "task_mean_jaccard": mean,
      "mask_pixels": int(mask.sum()),
      "map_mass_in_mask": float(heat[mask.astype(bool)].sum() / heat.sum()),
    }
    if task != "lift_cube":
      goal = np.load(folder(task) / "real_sim.npz")["goal_masks"][k]
      row["goal_share_salient"] = goal_share(heat, mask, goal)
    row["note"] = "chosen example, not typical"
    table.append(row)
  top_y = height - TOP_CM - side
  bottom_y = height - TOP_CM - 2 * side - ROW_GAP_CM
  bar_axis = figure.add_axes(
    (
      (width - RIGHT_CM + 0.25) / width,
      bottom_y / height,
      0.16 / width,
      (top_y + side - bottom_y) / height,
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
    description="HiResCAM of the Scratch ViT on one real frame per task and its "
    "overlap with the task-relevant mask."
  ).parse_args(argv)
  print(plot())


if __name__ == "__main__":
  main()
