from __future__ import annotations

import torch

from vbrl.tasks.utils.geometry import Box
from vbrl.tasks.utils.goal_marker import OUTLINE_WIDTH

from .geometry import HINGE_LIMIT, LINK_HALF_WIDTH, half_lengths

SIDES = {"right": -1.0, "left": 1.0}
OUTER_HALF_WIDTH = LINK_HALF_WIDTH + OUTLINE_WIDTH


def _extension_at_hinge(hinge: torch.Tensor, side: float) -> torch.Tensor:
  bend = hinge.abs()
  outer = OUTER_HALF_WIDTH * torch.tan(bend / 2.0)
  inner = torch.maximum(
    LINK_HALF_WIDTH * torch.tan(bend / 2.0),
    (LINK_HALF_WIDTH - OUTER_HALF_WIDTH * torch.cos(bend))
    / torch.sin(bend).clamp_min(1e-6),
  )
  return torch.where(side * hinge > 0.0, -inner, outer)


def side_strips(hinges: torch.Tensor) -> torch.Tensor:
  half = hinges.new_tensor(half_lengths(hinges.shape[-1] + 1))
  free = torch.full_like(hinges[..., :1], OUTLINE_WIDTH)
  strips = []
  for side in SIDES.values():
    joints = _extension_at_hinge(hinges, side)
    back = torch.cat((free, joints), dim=-1) + half
    front = torch.cat((joints, free), dim=-1) + half
    strips.append(torch.stack(((front - back) / 2.0, (front + back) / 2.0), dim=-1))
  return torch.stack(strips, dim=-2)


def goal_outlines(num_links: int) -> dict[str, dict[str, Box]]:
  bent = torch.full((num_links - 1,), HINGE_LIMIT)
  longest = side_strips(bent)[:, 0].tolist()
  half_strip = OUTLINE_WIDTH / 2.0
  outlines = {}
  for link, (center, half_length) in enumerate(longest):
    outline: dict[str, Box] = {
      name: ((center, side * (LINK_HALF_WIDTH + half_strip)), (half_length, half_strip))
      for name, side in SIDES.items()
    }
    end = {0: -1.0, num_links - 1: 1.0}.get(link)
    if end is not None:
      x = end * (half_lengths(num_links)[link] + half_strip)
      outline["cap"] = ((x, 0.0), (half_strip, OUTER_HALF_WIDTH))
    outlines[f"goal_marker_link{link}"] = outline
  return outlines


__all__ = ["SIDES", "goal_outlines", "side_strips"]
