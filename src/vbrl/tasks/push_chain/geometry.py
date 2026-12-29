from __future__ import annotations

import math

import torch

from vbrl.tasks.utils.geometry import Footprint, box_signed_distance, rotate

LINK_HALF_HEIGHT = 0.015
LINK_HALF_WIDTH = 0.015
END_LINK_HALF_LENGTH = 0.035
MIDDLE_LINK_HALF_LENGTH = 0.04375
PIN_RADIUS = 0.015
REST_HEIGHT = 0.016
HINGE_LIMIT = math.radians(97.0)
LINK_OVERLAP_PIXEL = 0.001
CHAIN_OVERLAP_PIXEL = 0.002


def half_lengths(num_links: int) -> tuple[float, ...]:
  middle = (MIDDLE_LINK_HALF_LENGTH,) * (num_links - 2)
  return (END_LINK_HALF_LENGTH, *middle, END_LINK_HALF_LENGTH)


def half_extents(num_links: int) -> tuple[tuple[float, float], ...]:
  return tuple((length, LINK_HALF_WIDTH) for length in half_lengths(num_links))


def center_link(num_links: int) -> int:
  return num_links // 2


def _along(yaw: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
  return torch.stack((length * torch.cos(yaw), length * torch.sin(yaw)), dim=-1)


def _ends(links: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  step = _along(links[..., 2], links.new_tensor(half_lengths(links.shape[-2])))
  return links[..., :2] - step, links[..., :2] + step


def _links_from_first(hinges: torch.Tensor) -> torch.Tensor:
  yaws = torch.cat((torch.zeros_like(hinges[..., :1]), hinges.cumsum(-1)), dim=-1)
  steps = _along(yaws, hinges.new_tensor(half_lengths(yaws.shape[-1])))
  offsets = (steps[..., :-1, :] + steps[..., 1:, :]).cumsum(-2)
  centers = torch.cat((torch.zeros_like(offsets[..., :1, :]), offsets), dim=-2)
  return torch.cat((centers, yaws[..., None]), dim=-1)


def chain_from_pose(pose: torch.Tensor) -> torch.Tensor:
  links = _links_from_first(pose[..., 3:])
  count = links.shape[-2]
  center = links[..., center_link(count), :]
  to_middle = 0.0 if count % 2 else half_lengths(count)[center_link(count)]
  middle = center[..., :2] - _along(center[..., 2], center.new_tensor(to_middle))
  turn = (pose[..., 2] - center[..., 2])[..., None]
  positions = pose[..., None, :2] + rotate(links[..., :2] - middle[..., None, :], turn)
  return torch.cat((positions, links[..., 2:] + turn[..., None]), dim=-1)


def reversed_links(links: torch.Tensor) -> torch.Tensor:
  flipped = links.flip(-2)
  return torch.cat((flipped[..., :2], flipped[..., 2:] + math.pi), dim=-1)


def pin_positions(links: torch.Tensor) -> torch.Tensor:
  return _ends(links)[1][..., :-1, :]


def chain_landmarks(links: torch.Tensor) -> torch.Tensor:
  back, front = _ends(links)
  hinges = (front[..., :-1, :] + back[..., 1:, :]) / 2.0
  return torch.cat((links[..., :2], hinges, back[..., :1, :], front[..., -1:, :]), -2)


def landmark_errors(chain: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
  current = chain_landmarks(chain)
  return torch.stack(
    [
      torch.linalg.vector_norm(current - chain_landmarks(target), dim=-1).amax(-1)
      for target in (goal, reversed_links(goal))
    ],
    dim=-1,
  )


def _box_distance(
  points: torch.Tensor, boxes: torch.Tensor, half: torch.Tensor
) -> torch.Tensor:
  return box_signed_distance(rotate(points - boxes[..., :2], -boxes[..., 2]), half)


def _part_distances(points: torch.Tensor, links: torch.Tensor) -> torch.Tensor:
  half = links.new_tensor(half_extents(links.shape[-2]))
  boxes = _box_distance(points.unsqueeze(-2), links, half)
  to_pins = points.unsqueeze(-2) - pin_positions(links)
  pins = torch.linalg.vector_norm(to_pins, dim=-1) - PIN_RADIUS
  return torch.cat((boxes, pins), dim=-1)


def chain_signed_distance(
  points: torch.Tensor, links: torch.Tensor, *, pins: bool = False
) -> torch.Tensor:
  parts = 2 * links.shape[-2] - 1 if pins else links.shape[-2]
  return _part_distances(points, links)[..., :parts].amin(-1)


def _axes(yaw: torch.Tensor) -> torch.Tensor:
  cos, sin = torch.cos(yaw), torch.sin(yaw)
  return torch.stack((torch.stack((cos, sin), -1), torch.stack((-sin, cos), -1)), -2)


def _rectangle_gap(
  a: torch.Tensor, a_half: torch.Tensor, b: torch.Tensor, b_half: torch.Tensor
) -> torch.Tensor:
  a, b = torch.broadcast_tensors(a, b)
  a_axes, b_axes = _axes(a[..., 2]), _axes(b[..., 2])
  axes = torch.cat((a_axes, b_axes), dim=-2)

  def radius(own: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    return ((axes @ own.mT).abs() * half.unsqueeze(-2)).sum(-1)

  center = (axes @ (b[..., :2] - a[..., :2]).unsqueeze(-1)).squeeze(-1).abs()
  return (center - radius(a_axes, a_half) - radius(b_axes, b_half)).amax(-1)


def self_gap(links: torch.Tensor) -> torch.Tensor:
  count = links.shape[-2]
  half = links.new_tensor(half_extents(count))
  pins = pin_positions(links)
  gaps = [
    _rectangle_gap(links[..., i, :], half[i], links[..., j, :], half[j])
    for i in range(count)
    for j in range(i + 2, count)
  ]
  gaps += [
    _box_distance(pins[..., k, :], links[..., j, :], half[j]) - PIN_RADIUS
    for k in range(count - 1)
    for j in range(count)
    if j not in (k, k + 1)
  ]
  gaps += [
    torch.linalg.vector_norm(pins[..., k, :] - pins[..., m, :], dim=-1) - 2 * PIN_RADIUS
    for k in range(count - 1)
    for m in range(k + 1, count - 1)
  ]
  return torch.stack(gaps, dim=-1).amin(-1)


def gap_to_boxes(links: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  half = links.new_tensor(half_extents(links.shape[-2])).unsqueeze(-2)
  poses = torch.cat((boxes[:, :2], boxes.new_zeros(len(boxes), 1)), dim=-1)
  rectangles = _rectangle_gap(links.unsqueeze(-2), half, poses, boxes[:, 2:])
  pins = _box_distance(pin_positions(links).unsqueeze(-2), poses, boxes[:, 2:])
  return torch.cat((rectangles, pins - PIN_RADIUS), dim=-2).amin((-2, -1))


class LinkOverlap:
  def __init__(self, num_links: int, device: str) -> None:
    self._footprints = [
      Footprint(
        (((0.0, 0.0), half),),
        half_width=half[0] + LINK_OVERLAP_PIXEL,
        resolution=round(2 * half[0] / LINK_OVERLAP_PIXEL) + 2,
        device=device,
      )
      for half in half_extents(num_links)
    ]

  def _overlap(self, chain: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    return torch.stack(
      [
        footprint.overlap(chain[:, link], goal[:, link])
        for link, footprint in enumerate(self._footprints)
      ],
      dim=-1,
    )

  def __call__(self, chain: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    overlaps = torch.stack(
      (self._overlap(chain, goal), self._overlap(chain, reversed_links(goal))), dim=1
    )
    best = overlaps.amin(-1).argmax(-1)
    return overlaps[torch.arange(len(chain), device=chain.device), best]


def _pixels(half_x: float, half_y: float) -> torch.Tensor:
  return torch.cartesian_prod(
    *(
      torch.arange(-half + CHAIN_OVERLAP_PIXEL / 2, half, CHAIN_OVERLAP_PIXEL)
      for half in (half_x, half_y)
    )
  )


class ChainOverlap:
  def __init__(self, num_links: int, device: str) -> None:
    disc = _pixels(PIN_RADIUS, PIN_RADIUS)
    disc = disc[torch.linalg.vector_norm(disc, dim=-1) <= PIN_RADIUS]
    parts = [_pixels(*half) for half in half_extents(num_links)]
    parts += [disc] * (num_links - 1)
    self._parts = [part.to(device) for part in parts]
    owner = torch.cat([torch.full((len(part),), i) for i, part in enumerate(parts)])
    self._earlier_parts = (torch.arange(len(parts)) < owner[:, None]).to(device)

  def goal_pixels(self, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pins = pin_positions(goal)
    poses = torch.cat(
      (goal, torch.cat((pins, torch.zeros_like(pins[..., :1])), -1)), dim=-2
    )
    points = torch.cat(
      [
        poses[:, None, i, :2] + rotate(part, poses[:, None, i, 2])
        for i, part in enumerate(self._parts)
      ],
      dim=1,
    )
    inside = _part_distances(points, goal[:, None]) <= 0.0
    return points, ~(inside & self._earlier_parts).any(-1)

  def coverage(
    self, chain: torch.Tensor, points: torch.Tensor, counted: torch.Tensor
  ) -> torch.Tensor:
    covered = chain_signed_distance(points, chain[:, None], pins=True) <= 0.0
    return (counted & covered).sum(-1) / counted.sum(-1)

  def __call__(self, chain: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    return self.coverage(chain, *self.goal_pixels(goal))


__all__ = [
  "ChainOverlap",
  "HINGE_LIMIT",
  "LINK_HALF_HEIGHT",
  "LINK_HALF_WIDTH",
  "LinkOverlap",
  "REST_HEIGHT",
  "center_link",
  "chain_from_pose",
  "chain_landmarks",
  "chain_signed_distance",
  "gap_to_boxes",
  "half_extents",
  "half_lengths",
  "landmark_errors",
  "pin_positions",
  "reversed_links",
  "self_gap",
]
