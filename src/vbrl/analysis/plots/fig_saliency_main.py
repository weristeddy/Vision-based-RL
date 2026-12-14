from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.feature_analysis import _read, raw_paths
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.saliency_common import (
  SALIENCY_CMAP,
  blank,
  load,
  overlay,
  scale,
)

OUTPUT = output("features/hirescam", "fig_saliency_main")
TASKS = ("lift_cube", "push_t", "push_chain")
VARIANTS = ("NatureCnn-FlattenRelu", "CompactVit-Svea", "DinoV2ViTS14-AfaFull6")
IMAGES = (
  ("real_sim", "sim_twin", "sim_image", "Twin"),
  ("real", "real", "real_image", "Real"),
)
# Parts closer than this count as overlapping.
SEPARATION_PX = 2
MIN_PART_PX = 20
TIE = 0.05
RANKS_KEPT = 3
LABEL_CM = 1.9
BAR_CM = 1.3
HEADER_CM = 0.9
PAIR_GAP_CM = 0.2
IMAGE_GAP_CM = 0.05
ROW_GAP_CM = 0.05
TASK_GAP_CM = 0.25
LEGEND_CM = 0.9


def parts(task: str) -> dict[str, Any]:
  from vbrl.analysis.dataset import folder

  twin = np.load(folder(task) / "real_sim.npz")
  found = {
    "object": twin["object_masks"],
    "gripper": twin["masks"] & ~twin["object_masks"] & ~twin["goal_masks"],
  }
  if task != "lift_cube":
    found["goal"] = twin["goal_masks"]
  return found


def candidates(task: str) -> Any:
  # Every part visible and no two parts within SEPARATION_PX of each other, the
  # goal as its filled footprint (the tape is an outline). The pairs already
  # passed the home rule.
  from scipy.ndimage import binary_fill_holes

  from vbrl.analysis.mechanism import dilate

  found = parts(task)
  keep = np.all([m.sum((1, 2)) >= MIN_PART_PX for m in found.values()], axis=0)
  if "goal" in found:
    found["goal"] = np.stack([binary_fill_holes(m) for m in found["goal"]])
  grown = {name: dilate(m, SEPARATION_PX) for name, m in found.items()}
  names = list(found)
  for i, a in enumerate(names):
    for b in names[i + 1 :]:
      keep &= ~(grown[a] & found[b]).any((1, 2))
  return np.flatnonzero(keep), found["object"].sum((1, 2))


def jaccard(task: str) -> dict[tuple[str, str], Any]:
  rows = _read(raw_paths(task)["jaccard"])
  out: dict[tuple[str, str], dict[int, float]] = {}
  for r in rows:
    if r["variant"] in VARIANTS:
      out.setdefault((r["variant"], r["image"]), {})[int(r["pair"])] = float(
        r["jaccard"]
      )
  return {k: np.array([v[i] for i in range(len(v))]) for k, v in out.items()}


def choose(task: str) -> list[dict]:
  # Most typical candidate: summed |J - mean J| / std J over the three variants
  # and both images; within TIE of the best, the larger object.
  values = jaccard(task)
  keep, object_px = candidates(task)
  score = sum(np.abs(v[keep] - v.mean()) / v.std(ddof=1) for v in values.values())
  order = np.argsort(score)
  close = [i for i in order if score[i] <= score[order[0]] * (1 + TIE)]
  chosen = max(close, key=lambda i: object_px[keep[i]])
  pairs = load(task)[0]
  rank = {int(i): r for r, i in enumerate(order, start=1)}
  rows = []
  for i in dict.fromkeys([*order[:RANKS_KEPT], chosen]):
    k = int(keep[i])
    row = {
      "task": task,
      "chosen": i == chosen,
      "rank": rank[int(i)],
      "pair": k,
      "trial": str(pairs["trial"][k]),
      "step": int(pairs["step"][k]),
      "score": float(score[i]),
      "candidates": len(keep),
      "object_px": int(object_px[k]),
    }
    for (variant, image), v in values.items():
      row[f"jaccard_{variant}_{image}"] = float(v[k])
      row[f"mean_{variant}_{image}"] = float(v.mean())
    rows.append(row)
  return rows


def plot(selected: dict[str, dict]) -> Any:
  # fig_saliency's style: per task the maps over the grey image, then the top
  # pixels against the mask with the Jaccard; the first column the real image
  # and its mask.
  import matplotlib as mpl
  from matplotlib.colors import to_rgb
  from matplotlib.patches import Patch

  from vbrl.analysis.plots.fig_saliency import BOTH, MASK, SALIENT, _corner, agreement

  plt = style.setup()
  loaded = {task: load(task) for task in selected}
  tops = {
    v: scale(
      [
        loaded[t][1][v][key][selected[t]["pair"]]
        for t in selected
        for key, *_ in IMAGES
      ]
    )
    for v in VARIANTS
  }
  columns = 1 + 2 * len(VARIANTS)
  rows = 2 * len(selected)
  width = style.FULL_WIDTH / style.CM
  side = (
    width - LABEL_CM - BAR_CM - len(VARIANTS) * (PAIR_GAP_CM + IMAGE_GAP_CM)
  ) / columns
  height = HEADER_CM + LEGEND_CM + rows * side + (rows - 1) * ROW_GAP_CM
  height += (len(selected) - 1) * TASK_GAP_CM
  figure = plt.figure(figsize=(style.FULL_WIDTH, height * style.CM))

  def axis_at(row: int, col: int) -> Any:
    group = (col + 1) // 2
    left = LABEL_CM + col * side + group * PAIR_GAP_CM + (col // 2) * IMAGE_GAP_CM
    top = HEADER_CM + row * (side + ROW_GAP_CM) + (row // 2) * TASK_GAP_CM
    axis = figure.add_axes(
      ((left) / width, (height - top - side) / height, side / width, side / height)
    )
    blank(axis)
    return axis

  for t, (task, choice) in enumerate(selected.items()):
    pairs, maps = loaded[task]
    k = choice["pair"]
    mask = pairs["mask"][k].astype(bool)
    real = pairs["real_image"][k].transpose(1, 2, 0)
    axis = axis_at(2 * t, 0)
    axis.imshow(real)
    axis.set_ylabel(style.TASKS[task].name, rotation=0, ha="right", va="center")
    if t == 0:
      axis.set_title("Real image", fontsize=style.TICK_SIZE, pad=14)
    shown = np.repeat(real.mean(-1, keepdims=True) / 255.0, 3, -1) * 0.55 + 0.4
    shown[mask] = to_rgb(MASK)
    axis_at(2 * t + 1, 0).imshow(shown)
    for j, variant in enumerate(VARIANTS):
      for c, (key, image, picture, name) in enumerate(IMAGES):
        heat = maps[variant][key][k].astype(np.float32)
        axis = axis_at(2 * t, 1 + 2 * j + c)
        axis.imshow(overlay(pairs[picture][k], heat, tops[variant]))
        if t == 0:
          axis.set_title(name, fontsize=style.TICK_SIZE, pad=2)
          if c == 0:
            axis.annotate(
              style.VARIANTS[variant].name,
              (1.0, 1.0),
              xycoords="axes fraction",
              xytext=(0, 13),
              textcoords="offset points",
              ha="center",
              fontsize=style.TICK_SIZE,
            )
        agreed, _ = agreement(pairs[picture][k], heat, mask)
        axis = axis_at(2 * t + 1, 1 + 2 * j + c)
        axis.imshow(agreed)
        _corner(axis, f"{choice[f'jaccard_{variant}_{image}']:.2f}")
  bar_axis = figure.add_axes(
    (
      (width - BAR_CM + 0.25) / width,
      (LEGEND_CM) / height,
      0.16 / width,
      (height - HEADER_CM - LEGEND_CM) / height,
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
  return style.save(figure, OUTPUT), tops


def build() -> Any:
  rows = [r for task in TASKS for r in choose(task)]
  selected = {r["task"]: r for r in rows if r["chosen"]}
  path, tops = plot(selected)
  for r in rows:
    r |= {f"scale_{v}": top for v, top in tops.items()}
    r["normalization"] = "map / 99th percentile of the variant's shown maps"
  write_csv(OUTPUT.with_suffix(".csv"), rows)
  return path


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="HiResCAM, one typical frame per task (main text)."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
