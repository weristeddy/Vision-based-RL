from __future__ import annotations

from collections.abc import Sequence

import torch
from mjlab.utils.lab_api.math import euler_xyz_from_quat

Box = tuple[tuple[float, float], tuple[float, float]]


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
  return euler_xyz_from_quat(quat)[2]


def rotate(points: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  x, y = points.unbind(-1)
  cos, sin = torch.cos(yaw), torch.sin(yaw)
  return torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)


def box_signed_distance(
  points: torch.Tensor, half_extents: torch.Tensor
) -> torch.Tensor:
  q = points.abs() - half_extents
  outside = torch.linalg.vector_norm(q.clamp_min(0.0), dim=-1)
  return outside + q.amax(-1).clamp_max(0.0)


class Footprint:
  def __init__(
    self,
    boxes: Sequence[Box],
    *,
    half_width: float,
    resolution: int = 64,
    device: torch.device | str = "cpu",
  ) -> None:
    self.centers, self.half_extents = torch.tensor(boxes, device=device).unbind(1)
    axis = (torch.arange(resolution, device=device) + 0.5) * (
      2 * half_width / resolution
    )
    grid = torch.cartesian_prod(axis - half_width, axis - half_width)
    self._pixels = grid[self._inside(grid)]

  def _inside(self, points: torch.Tensor) -> torch.Tensor:
    offsets = (points.unsqueeze(-2) - self.centers).abs()
    return (offsets <= self.half_extents).all(-1).any(-1)

  def signed_distance(self, points: torch.Tensor) -> torch.Tensor:
    offsets = points.unsqueeze(-2) - self.centers
    return box_signed_distance(offsets, self.half_extents).amin(-1)

  def overlap(self, pose: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    shift = (goal[:, :2] - pose[:, :2])[:, None]
    points = rotate(self._pixels, goal[:, 2:]) + shift
    return self._inside(rotate(points, -pose[:, 2:])).float().mean(-1)


__all__ = ["Box", "Footprint", "box_signed_distance", "rotate", "yaw_from_quat"]
