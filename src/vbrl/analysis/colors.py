from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis.dataset import (
  MIN_PIXELS,
  TRAINING,
  _tape,
  _wrist_red,
  folder,
  probe_states,
  render_set,
)
from vbrl.analysis.mechanism import OUT, dilate
from vbrl.analysis.plot_style import TASKS

SIM_SAMPLE = 2000
SEED = 0
ERODE_PX = 2
CHANNELS = ("hue_deg", "saturation", "value")


def _hsv(image: Any, mask: Any) -> list[float] | None:
  import cv2

  if mask.sum() < MIN_PIXELS:
    return None
  hsv = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)[mask]
  angle = np.radians(hsv[:, 0])
  hue = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) % 360
  return [float(hue), float(hsv[:, 1].mean()), float(hsv[:, 2].mean())]


def _parts(masks: dict, k: int) -> dict[str, Any]:
  robot = dilate(masks["robot_masks"][k : k + 1], ERODE_PX)[0]
  inner = ~dilate(~masks["object_masks"][k : k + 1], ERODE_PX)[0]
  goal = (
    masks["goal_masks"][k]
    & ~robot
    & ~dilate(masks["object_masks"][k : k + 1], ERODE_PX)[0]
  )
  return {"object": inner & ~robot, "goal": goal}


def _real_segmentation(task: str, view: Any, image: Any) -> dict[str, Any]:
  from vbrl.rig.measure import colour_masks

  if task == "lift_cube":
    return {
      "object": _wrist_red(image).astype(bool),
      "goal": np.zeros(image.shape[:2], bool),
    }
  return {
    "object": colour_masks(view, image)[0].astype(bool),
    "goal": _tape(view, image),
  }


def measure(task: str) -> list[dict]:
  # Mean HSV of object and goal marker per image: every real frame of the pairs
  # (the twin's mask, eroded, within the real color segmentation) and a sample of
  # probe states rendered in the training distribution (the exact masks).
  from vbrl.rig.measure import view_for

  rows = []
  real = dict(np.load(folder(task) / "real.npz"))
  images = real["obs_camera"].transpose(0, 2, 3, 1)
  view = view_for(images[0])
  for k, image in enumerate(images):
    seen = _real_segmentation(task, view, image)
    for part, mask in _parts(real, k).items():
      value = _hsv(image, mask & seen[part])
      if value is not None:
        rows.append(
          {
            "source": "real",
            "part": part,
            "image": k,
            **dict(zip(CHANNELS, value, strict=True)),
          }
        )
  states = probe_states(task, "train")
  pick = np.sort(np.random.default_rng(SEED).choice(len(states), SIM_SAMPLE, False))
  sim = render_set(task, TRAINING, states.take(pick), rig=True)
  for k in range(len(pick)):
    image = sim["obs_camera"][k].transpose(1, 2, 0)
    for part, mask in _parts(sim, k).items():
      value = _hsv(image, mask)
      if value is not None:
        rows.append(
          {
            "source": "training",
            "part": part,
            "image": int(pick[k]),
            **dict(zip(CHANNELS, value, strict=True)),
          }
        )
  return [{"task": task, **r} for r in rows]


def main(argv: Any = None) -> None:
  from vbrl.analysis.feature_analysis import _write

  parser = argparse.ArgumentParser(description="Real against training colors.")
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    path = OUT / f"colors_{task}.csv.gz"
    if args.force or not path.is_file():
      print(_write(path, measure(task)))


if __name__ == "__main__":
  main()


__all__ = ["CHANNELS", "measure"]
