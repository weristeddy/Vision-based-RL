from __future__ import annotations

from vbrl.tasks.utils.geometry import Box
from vbrl.tasks.utils.goal_marker import OUTLINE_WIDTH as W

from .geometry import CROSSBAR, STEM

GOAL_MARKER = "goal_marker"


def _edges(box: Box) -> tuple[float, float, float, float]:
  (x, y), (half_x, half_y) = box
  return x - half_x, x + half_x, y - half_y, y + half_y


def goal_outline() -> dict[str, Box]:
  left, right, bottom, shoulder = _edges(CROSSBAR)
  stem_left, stem_right, _, top = _edges(STEM)
  spans = {
    "bottom": (left - W, right + W, bottom - W, bottom),
    "crossbar_left": (left - W, left, bottom, shoulder),
    "crossbar_right": (right, right + W, bottom, shoulder),
    "shoulder_left": (left - W, stem_left, shoulder, shoulder + W),
    "shoulder_right": (stem_right, right + W, shoulder, shoulder + W),
    "stem_left": (stem_left - W, stem_left, shoulder + W, top),
    "stem_right": (stem_right, stem_right + W, shoulder + W, top),
    "top": (stem_left - W, stem_right + W, top, top + W),
  }
  return {
    name: (((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2))
    for name, (x0, x1, y0, y1) in spans.items()
  }


__all__ = ["GOAL_MARKER", "goal_outline"]
