from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import mujoco
import numpy as np
import torch
import tyro
from scipy.optimize import minimize

from vbrl.asset_zoo.objects import CUBE_XML, PUSH_T_XML, push_chain_xml
from vbrl.rig.view import ExternalView
from vbrl.tasks.push_chain.geometry import (
  HINGE_LIMIT,
  LINK_HALF_WIDTH,
  ChainOverlap,
  chain_from_pose,
  half_lengths,
  pin_positions,
)
from vbrl.tasks.push_t.geometry import t_footprint

Task = Literal["lift_cube", "push_t", "push_chain"]

CHROMATICITY_MARGIN = 0.04
MIN_INTENSITY = 20.0
MIN_IOU = 0.8
WORKSPACE = ((0.35, 0.0), (0.30, 0.35))
YAW_STEPS = 36
SHAPE_CANDIDATES = 1764
STARTS = 3
ANGLES = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
CIRCLE = np.c_[np.cos(ANGLES), np.sin(ANGLES)]


@dataclass(frozen=True)
class Fit:
  pose: list[float]
  iou: float
  reliable: bool


@dataclass(frozen=True)
class Part:
  body: int
  center: np.ndarray
  extent: np.ndarray
  round: bool
  bottom: float
  top: float

  def outline(self, grow: float = 0.0) -> np.ndarray:
    if self.round:
      return self.center + (self.extent[0] + grow) * CIRCLE
    return rectangle(self.center, self.extent + grow)


def rectangle(center: Any, half_extents: Any, samples: int = 16) -> np.ndarray:
  t = np.linspace(-1.0, 1.0, samples, endpoint=False)
  one = np.ones(samples)
  edges = np.concatenate(
    (np.c_[t, -one], np.c_[one, t], np.c_[-t, one], np.c_[-one, -t])
  )
  return edges * half_extents + center


def object_parts(xml: Path) -> list[Part]:
  model = mujoco.MjModel.from_xml_path(str(xml))
  solids = [model.geom(i) for i in range(model.ngeom) if model.geom_contype[i]]
  bodies = sorted(
    {int(geom.bodyid[0]) for geom in solids}, key=lambda b: model.body(b).name
  )
  parts = []
  for geom in solids:
    cylinder = geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    half_height = geom.size[1] if cylinder else geom.size[2]
    parts.append(
      Part(
        body=bodies.index(int(geom.bodyid[0])),
        center=geom.pos[:2],
        extent=geom.size[:1] if cylinder else geom.size[:2],
        round=cylinder,
        bottom=geom.pos[2] - half_height,
        top=geom.pos[2] + half_height,
      )
    )
  return parts


def chain_links(pose: Any) -> np.ndarray:
  return chain_from_pose(torch.tensor(np.asarray(pose, dtype=float))).numpy()


def fill(mask: np.ndarray, pixels: np.ndarray) -> None:
  cv2.fillPoly(mask, [np.round(pixels * 16).astype(np.int32)], 1, shift=4)


def largest_region(mask: np.ndarray) -> np.ndarray:
  contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
  region = np.zeros_like(mask)
  if contours:
    cv2.drawContours(region, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
  return region


class Measurement:
  def __init__(self, view: ExternalView, task: Task, num_links: int = 3) -> None:
    xml = {
      "lift_cube": CUBE_XML,
      "push_t": PUSH_T_XML,
      "push_chain": push_chain_xml(num_links),
    }[task]
    self.view = view
    self.task = task
    self.num_links = num_links
    self.parts = object_parts(xml)
    self.floor = min(part.bottom for part in self.parts)
    self.height = max(part.top for part in self.parts) - self.floor

  def object(self, image: np.ndarray) -> Fit:
    silhouette, _ = self.color_masks(image)
    return self._fit(silhouette, self.render_object, self.height / 2)

  def goal(self, image: np.ndarray) -> Fit:
    _, hole = self.color_masks(image)
    return self._fit(hole, self.render_goal, 0.0, extra=(0.0,))

  def overlap(self, pose: Any, goal: Any) -> float:
    if self.task == "push_chain":
      links = [
        torch.tensor(chain_links(p), dtype=torch.float)[None] for p in (pose, goal)
      ]
      return float(ChainOverlap(self.num_links, "cpu")(*links))
    current, target = torch.tensor([pose]).float(), torch.tensor([goal]).float()
    return float(t_footprint().overlap(current, target))

  def color_masks(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    intensity = image.sum(axis=-1, dtype=np.float32)
    workspace = self._empty()
    fill(workspace, self._place(rectangle(*WORKSPACE), (0.0, 0.0, 0.0), 0.0))
    valid = (workspace > 0) & (intensity > MIN_INTENSITY)
    green = image[..., 1] / np.maximum(intensity, 1.0)
    green -= np.median(green[valid])
    red = ((green < -CHROMATICITY_MARGIN) & valid).astype(np.uint8)
    tape = ((green > CHROMATICITY_MARGIN) & valid).astype(np.uint8)
    return largest_region(red), largest_region(tape) & (1 - tape)

  def render_object(self, pose: Any) -> np.ndarray:
    mask = self._empty()
    bodies = chain_links(pose) if self.task == "push_chain" else [pose]
    for part in self.parts:
      pixels = [
        self._place(part.outline(), bodies[part.body], level - self.floor)
        for level in (part.bottom, part.top)
      ]
      fill(mask, cv2.convexHull(np.concatenate(pixels).astype(np.float32))[:, 0])
    return mask

  def render_goal(self, pose_and_slack: Any) -> np.ndarray:
    *pose, slack = pose_and_slack
    mask = self._empty()
    if self.task == "push_chain":
      self._fill_chain_tape(mask, pose, slack)
    else:
      for part in self.parts:
        fill(mask, self._place(part.outline(slack), pose, 0.0))
    return mask

  def _fill_chain_tape(self, mask: np.ndarray, pose: Any, slack: float) -> None:
    width = LINK_HALF_WIDTH + slack
    links = chain_links(pose)
    for i, (link, half) in enumerate(zip(links, half_lengths(len(links)), strict=True)):
      back = half + (slack if i == 0 else 0.0)
      front = half + (slack if i == len(links) - 1 else 0.0)
      box = rectangle(((front - back) / 2, 0.0), ((front + back) / 2, width))
      fill(mask, self._place(box, link, 0.0))
    origin = (0.0, 0.0, 0.0)
    pins = pin_positions(torch.tensor(links)).numpy()
    for i, (pin, hinge) in enumerate(zip(pins, pose[3:], strict=True)):
      fill(mask, self._place(pin + width * CIRCLE, origin, 0.0))
      yaws = links[i : i + 2, 2]
      side = -1.0 if hinge >= 0.0 else 1.0
      first, second = side * np.c_[-np.sin(yaws), np.cos(yaws)]
      miter = (first + second) / (1.0 + first @ second)
      corner = pin + width * np.array((np.zeros(2), first, miter, second))
      fill(mask, self._place(corner, origin, 0.0))

  def _empty(self) -> np.ndarray:
    return np.zeros(self.view.size[::-1], np.uint8)

  def _place(self, local: np.ndarray, pose: Any, height: float) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    xy = local @ np.array(((c, s), (-s, c))) + (x, y)
    return self.view.project(self.view.above_table(xy, height))

  def _shapes(self) -> list[tuple[float, ...]]:
    if self.task == "lift_cube":
      return [(yaw,) for yaw in np.linspace(0.0, np.pi / 2, YAW_STEPS // 4, False)]
    yaws = np.linspace(-np.pi, np.pi, YAW_STEPS, endpoint=False)
    if self.task == "push_t":
      return [(yaw,) for yaw in yaws]
    joints = self.num_links - 1
    steps = max(2, round((SHAPE_CANDIDATES / YAW_STEPS) ** (1 / joints)))
    hinges = np.linspace(-HINGE_LIMIT, HINGE_LIMIT, steps)
    return list(itertools.product(yaws, *[hinges] * joints))

  def _centroid(self, shape: tuple[float, ...]) -> np.ndarray:
    if self.task != "push_chain":
      return np.zeros(2)
    links = chain_links((0.0, 0.0, *shape))
    return np.average(links[:, :2], axis=0, weights=half_lengths(len(links)))

  def _fit(self, observed: Any, render: Any, height: float, extra: tuple = ()) -> Fit:
    shapes = self._shapes()
    size = 2 + len(shapes[0])
    if not observed.any():
      return Fit([math.nan] * size, 0.0, False)
    rows, columns = np.nonzero(observed)
    center = self.view.on_table((columns.mean(), rows.mean()), height)
    observed = observed > 0

    def cost(pose: np.ndarray) -> float:
      rendered = render(pose) > 0
      return 1.0 - (rendered & observed).sum() / (rendered | observed).sum()

    def refine(pose: np.ndarray) -> np.ndarray:
      for step in (0.01, 0.002):
        steps = np.full(len(pose), step)
        steps[2:size] *= 10.0
        simplex = np.vstack((pose, pose + np.diag(steps)))
        options = {"initial_simplex": simplex, "xatol": 1e-5, "fatol": 1e-6}
        pose = minimize(cost, pose, method="Nelder-Mead", options=options).x
      return pose

    starts = [np.array((*(center - self._centroid(s)), *s, *extra)) for s in shapes]
    pose = min(map(refine, sorted(starts, key=cost)[:STARTS]), key=cost)
    pose[2] = math.remainder(
      pose[2], np.pi / 2 if self.task == "lift_cube" else 2 * np.pi
    )
    iou = 1.0 - cost(pose)
    return Fit(pose[:size].tolist(), float(iou), bool(iou >= MIN_IOU))


def read_image(path: Path) -> np.ndarray:
  return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def write_image(path: Path, image: np.ndarray) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def outlined(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
  contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
  return cv2.drawContours(image.copy(), contours, -1, (255, 0, 255), 1)


def measure(
  task: tyro.conf.Positional[Task],
  image: tyro.conf.Positional[Path],
  goal: str | None = None,
  save: Path | None = None,
  annotate: Path | None = None,
  links: int = 3,
) -> None:
  if image.suffix == ".yaml":
    from vbrl.deployment.camera import still
    from vbrl.deployment.config import load_task

    frame = still(load_task(image).rig.cameras["external"])
  else:
    frame = read_image(image)
  measurement = Measurement(ExternalView.for_image(frame), task, links)
  wants_object = goal is not None or task == "lift_cube"
  fit = measurement.object(frame) if wants_object else measurement.goal(frame)
  print(
    np.round(fit.pose, 4), f"IoU {fit.iou:.3f}", "" if fit.reliable else "UNRELIABLE"
  )
  if goal:
    is_file = goal.endswith(".json")
    target = json.loads(Path(goal).read_text())["goal"] if is_file else goal.split(",")
    overlap = measurement.overlap(fit.pose, [float(value) for value in target])
    print(f"overlap {overlap:.3f}")
  if save:
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps({"goal": fit.pose, "iou": fit.iou}, indent=2) + "\n")
  if annotate:
    render = measurement.render_object if wants_object else measurement.render_goal
    pose = fit.pose if wants_object else [*fit.pose, 0.0]
    write_image(annotate, outlined(frame, render(pose)))


def main() -> None:
  tyro.cli(measure, prog="vbrl-measure")


if __name__ == "__main__":
  main()


__all__ = ["Fit", "Measurement", "read_image", "write_image"]
