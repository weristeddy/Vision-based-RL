from __future__ import annotations

from vbrl.tasks.utils.geometry import Box, Footprint

HALF_HEIGHT = 0.012
REST_HEIGHT = 0.013
OVERLAP_HALF_WIDTH = 0.09
CENTER_OF_MASS_Y = (0.06 * -0.0225 + 0.045 * 0.0375) / (0.06 + 0.045)

CROSSBAR: Box = ((0.0, -0.0225 - CENTER_OF_MASS_Y), (0.06, 0.015))
STEM: Box = ((0.0, 0.0375 - CENTER_OF_MASS_Y), (0.015, 0.045))


def t_footprint(device: str = "cpu") -> Footprint:
  return Footprint((CROSSBAR, STEM), half_width=OVERLAP_HALF_WIDTH, device=device)


__all__ = ["CROSSBAR", "HALF_HEIGHT", "REST_HEIGHT", "STEM", "t_footprint"]
