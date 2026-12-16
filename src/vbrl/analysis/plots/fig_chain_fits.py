from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.plots.common import output

OUTPUT = output("features/probes", "fig_chain_fits")
GOAL_OUTPUT = output("features/probes", "fig_goal_fits")
FRAMES = 20
COLUMNS = 5
SEED = 0
# The fitted chain's outline (magenta), its first link (red) and last link (blue).
OUTLINE = (255, 0, 255)
ENDS = ((230, 30, 30), (30, 90, 255))
CROP_PX = 90


def overlay(image: Any, pose: Any, goal: bool = False) -> Any:
  # The goal: its footprint (the tape's inner edge) on the table.
  import cv2

  from vbrl.rig.measure import _placed, links, render_goal, render_object, view_for

  view = view_for(image)
  out = image.copy()
  if goal:
    mask = render_goal(view, "push_chain", (*pose, 0.0))
  else:
    mask = render_object(view, "push_chain", pose)
  contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
  cv2.drawContours(out, contours, -1, OUTLINE, 1)
  chain = links(pose)
  for link, color in zip((0, len(chain) - 1), ENDS, strict=True):
    height = 0.0 if goal else 0.02
    u, v = view.project(_placed(view, np.zeros((1, 2)), chain[link], height))[0]
    cv2.circle(out, (round(u), round(v)), 2, color, -1)
  ys, xs = np.nonzero(mask)
  top = int(np.clip(ys.mean() - CROP_PX / 2, 0, image.shape[0] - CROP_PX))
  left = int(np.clip(xs.mean() - CROP_PX / 2, 0, image.shape[1] - CROP_PX))
  return out[top : top + CROP_PX, left : left + CROP_PX]


def plot(goal: bool = False) -> Any:
  from vbrl.analysis.dataset import in_view

  plt = style.setup()
  real = dict(np.load(folder("push_chain") / "real.npz"))
  field = "goals" if goal else "objects"
  shown = np.flatnonzero(
    in_view("push_chain", "real", "goal_world" if goal else "chain_world")
  )
  pick = np.sort(np.random.default_rng(SEED).choice(shown, FRAMES, False))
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
    axis.imshow(overlay(image, real[field][k], goal))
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
            map(float, real[field][k]),
            strict=True,
          )
        ),
      }
    )
  path = GOAL_OUTPUT if goal else OUTPUT
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(description="Fitted chain on real frames.").parse_args(argv)
  print(plot())
  print(plot(goal=True))


if __name__ == "__main__":
  main()
