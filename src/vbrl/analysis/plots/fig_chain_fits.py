from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.plots.common import output

OUTPUT = output("features/probes", "fig_chain_fits")
FRAMES = 20
COLUMNS = 5
SEED = 0
# The fitted chain's outline (magenta), its first link (red) and last link (blue).
OUTLINE = (255, 0, 255)
ENDS = ((230, 30, 30), (30, 90, 255))
CROP_PX = 90


def overlay(image: Any, pose: Any) -> Any:
  import cv2

  from vbrl.rig.measure import _placed, links, render_object, view_for

  view = view_for(image)
  out = image.copy()
  mask = render_object(view, "push_chain", pose)
  contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
  cv2.drawContours(out, contours, -1, OUTLINE, 1)
  chain = links(pose)
  for link, color in zip((0, len(chain) - 1), ENDS, strict=True):
    u, v = view.project(_placed(view, np.zeros((1, 2)), chain[link], 0.02))[0]
    cv2.circle(out, (round(u), round(v)), 2, color, -1)
  ys, xs = np.nonzero(mask)
  top = int(np.clip(ys.mean() - CROP_PX / 2, 0, image.shape[0] - CROP_PX))
  left = int(np.clip(xs.mean() - CROP_PX / 2, 0, image.shape[1] - CROP_PX))
  return out[top : top + CROP_PX, left : left + CROP_PX]


def plot() -> Any:
  plt = style.setup()
  real = dict(np.load(folder("push_chain") / "real.npz"))
  pick = np.sort(np.random.default_rng(SEED).choice(len(real["trial"]), FRAMES, False))
  rows = -(-FRAMES // COLUMNS)
  figure, axes = plt.subplots(
    rows,
    COLUMNS,
    figsize=(style.FULL_WIDTH, rows / COLUMNS * style.FULL_WIDTH),
    layout="constrained",
  )
  table = []
  for axis, k in zip(axes.flat, pick, strict=True):
    image = real["obs_camera"][k].transpose(1, 2, 0)
    axis.imshow(overlay(image, real["objects"][k]))
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(f"Pair {k}", fontsize=style.TICK_SIZE, pad=2)
    table.append(
      {
        "pair": int(k),
        "trial": str(real["trial"][k]),
        "step": int(real["step"][k]),
        **dict(
          zip(
            ("x", "y", "yaw", "hinge_1", "hinge_2"),
            map(float, real["objects"][k]),
            strict=True,
          )
        ),
      }
    )
  write_csv(OUTPUT.with_suffix(".csv"), table)
  return style.save(figure, OUTPUT)


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(description="Fitted chain on real frames.").parse_args(argv)
  print(plot())


if __name__ == "__main__":
  main()
