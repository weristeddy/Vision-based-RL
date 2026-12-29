from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import mujoco
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg

from vbrl.scenes.builder import GOAL_COLOUR_EVENT
from vbrl.scenes.presets import RIG_GOAL_COLOUR

from .events import shared_material_rgb
from .geometry import Box

GOAL_RGBA = (0.16, 0.62, 0.29, 1.0)
OUTLINE_WIDTH = 0.015
OUTLINE_HALF_THICKNESS = 0.0012
OUTLINE_TOP_Z = 0.0002
GOAL_MARKER_Z = OUTLINE_TOP_Z - 2 * OUTLINE_HALF_THICKNESS


def goal_marker_spec(name: str, boxes: Mapping[str, Box]) -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.add_material(name="goal_green", rgba=GOAL_RGBA)
  body = spec.worldbody.add_body(name=name, mocap=True)
  for geom, (center, half_extents) in boxes.items():
    body.add_geom(
      name=geom,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(*half_extents, OUTLINE_HALF_THICKNESS),
      pos=(*center, OUTLINE_HALF_THICKNESS),
      material="goal_green",
      contype=0,
      conaffinity=0,
      mass=0.0,
    )
  return spec


def add_goal_markers(
  cfg: ManagerBasedRlEnvCfg, markers: Mapping[str, Mapping[str, Box]]
) -> None:
  for name, boxes in markers.items():
    cfg.scene.entities[name] = EntityCfg(spec_fn=partial(goal_marker_spec, name, boxes))
  cfg.events[GOAL_COLOUR_EVENT] = EventTermCfg(
    func=shared_material_rgb,
    mode="reset",
    params={"entity_names": tuple(markers), "ranges": RIG_GOAL_COLOUR},
  )


__all__ = ["GOAL_MARKER_Z", "OUTLINE_WIDTH", "add_goal_markers", "goal_marker_spec"]
