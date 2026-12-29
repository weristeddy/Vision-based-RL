from __future__ import annotations

from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg

from .presets import get_preset
from .randomization import scene_events, sweep_event
from .table import table_spec

GOAL_COLOUR_EVENT = "goal_color"
SCENE_EVENTS = (
  "table_material",
  "object_color",
  "object_color_sweep",
  "goal_color_sweep",
  "light_position",
  "light_direction",
  "light_intensity",
  "camera_position",
  "camera_orientation",
  "background",
)


def _object_spec(path: str) -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(path)


def replace_scene(
  cfg: ManagerBasedRlEnvCfg, scene: str, *, camera_model: str | None = None
) -> ManagerBasedRlEnvCfg:
  preset = get_preset(scene)
  if "camera_position" in cfg.events:
    camera_model = cfg.events["camera_position"].params["asset_cfg"].camera_names[0]
  for name in SCENE_EVENTS:
    cfg.events.pop(name, None)
  cfg.scene.entities["table"] = EntityCfg(spec_fn=partial(table_spec, preset))
  if camera_model is None:
    return cfg

  object_name = next(
    name
    for name in cfg.scene.entities
    if name not in ("robot", "table") and not name.startswith("goal_marker")
  )
  spec = cfg.scene.entities[object_name].spec_fn()
  cfg.events.update(
    scene_events(
      preset,
      object_name=object_name,
      object_materials=tuple(material.name for material in spec.materials),
      camera_model=camera_model,
    )
  )
  goal = cfg.events.get(GOAL_COLOUR_EVENT)
  if goal is not None and preset.goal_colour is not None:
    goal.params["ranges"] = preset.goal_colour
  if goal is not None and preset.sweep_goal_colour:
    cfg.events["goal_color_sweep"] = sweep_event(goal.params["entity_names"])
  return cfg


def apply_scene(
  cfg: ManagerBasedRlEnvCfg,
  scene: str,
  *,
  object_name: str,
  object_xml: Path,
  camera_model: str | None = None,
) -> ManagerBasedRlEnvCfg:
  cfg.scene.entities["table"] = EntityCfg()
  cfg.scene.entities[object_name] = EntityCfg(
    spec_fn=partial(_object_spec, str(object_xml))
  )
  return replace_scene(cfg, scene, camera_model=camera_model)


__all__ = ["GOAL_COLOUR_EVENT", "apply_scene", "replace_scene"]
