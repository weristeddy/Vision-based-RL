from __future__ import annotations

from functools import cache
from typing import Any

import mujoco
import torch
import warp as wp
from mjlab.envs.mdp import dr, resolve_env_ids
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import sensor_context

from .presets import SWEEP_COLOURS, RgbRange, ScenePreset, TextureBank, sweep_rgb
from .table import BACKDROPS, BANK_MATERIAL, BANK_TEXTURE, LIGHT

LIGHT_POSITION = {0: (-0.75, 0.75), 1: (-0.75, 0.75), 2: (0.75, 2.35)}
LIGHT_DIRECTION = {0: (-0.45, 0.45), 1: (-0.45, 0.45), 2: (-1.0, -0.55)}
LIGHT_INTENSITY = {
  "diffuse": (0.34, 1.30),
  "specular": (0.02, 0.18),
  "ambient": (0.04, 0.16),
  "warmth": (-0.25, 0.25),
  "shadow_probability": 0.5,
}
CAMERA_POSITION_M = {"external_cam": 0.025, "cam": 0.005}
CAMERA_ROTATION_RAD = 0.03


@requires_model_fields(
  "light_diffuse", "light_specular", "light_ambient", "light_castshadow"
)
def randomize_light_intensity(
  env: Any,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  diffuse: tuple[float, float],
  specular: tuple[float, float],
  ambient: tuple[float, float],
  warmth: tuple[float, float],
  shadow_probability: float,
  colour: tuple[float, float, float] | None = None,
) -> None:
  ids = resolve_env_ids(env, env_ids).long()
  light = env.scene[asset_cfg.name].indexing.light_ids[asset_cfg.light_ids]
  grid = (ids[:, None], light)

  def draw(low: float, high: float) -> torch.Tensor:
    return torch.rand(len(ids), 1, 1, device=env.device) * (high - low) + low

  tilt = draw(*warmth)
  ones = torch.ones_like(tilt)
  tint = torch.cat((ones + tilt, ones, ones - tilt), dim=2)
  drawn = draw(*diffuse) * tint
  if colour is not None:
    drawn = torch.tensor(colour, device=env.device).expand_as(drawn)
  model = env.sim.model
  model.light_diffuse[grid] = drawn
  model.light_specular[grid] = draw(*specular).expand_as(tint)
  model.light_ambient[grid] = draw(*ambient).expand_as(tint)
  model.light_castshadow[grid] = (
    torch.rand(len(ids), 1, device=env.device) < shadow_probability
  )


@requires_model_fields("mat_rgba", "geom_rgba")
def sweep_colours(
  env: Any, env_ids: torch.Tensor | None, entity_names: tuple[str, ...]
) -> None:
  ids = resolve_env_ids(env, env_ids).long()
  chart = torch.tensor([sweep_rgb(k) for k in range(SWEEP_COLOURS)], device=env.device)
  rgb = chart[ids * SWEEP_COLOURS // env.num_envs][:, None]
  for name in entity_names:
    index = env.scene[name].indexing
    if len(index.mat_ids):
      env.sim.model.mat_rgba[ids[:, None], index.mat_ids, :3] = rgb
    else:
      env.sim.model.geom_rgba[ids[:, None], index.geom_ids, :3] = rgb


def give_every_env_its_own_background() -> None:
  create = sensor_context.mjwarp.create_render_context
  if getattr(create, "_vbrl_per_world_skybox", False):
    return

  def create_render_context(*args: Any, **kwargs: Any) -> Any:
    context = create(*args, **kwargs)
    worlds = int(kwargs.get("nworld", 1))
    for field in ("skybox_tex_id", "skybox_face_width"):
      values = getattr(context, field).numpy()
      if worlds > 1 and values.shape[0] == 1:
        setattr(context, field, wp.array(values.repeat(worlds), dtype=int))
    return context

  create_render_context._vbrl_per_world_skybox = True
  sensor_context.mjwarp.create_render_context = create_render_context


@cache
def _skyboxes(model: mujoco.MjModel) -> tuple[int, ...]:
  skybox = mujoco.mjtTexture.mjTEXTURE_SKYBOX
  return tuple(i for i in range(model.ntex) if model.tex_type[i] == skybox)


def randomize_background(env: Any, env_ids: torch.Tensor | None, count: int) -> None:
  context = env.scene.sensor_context
  if context is None:
    return
  slots = wp.to_torch(context.render_context.skybox_tex_id)
  if len(slots) != env.num_envs:
    return
  choices = torch.tensor(
    _skyboxes(env.sim.mj_model), device=slots.device, dtype=slots.dtype
  )
  ids = resolve_env_ids(env, env_ids).long()
  picks = torch.randint(min(count, len(choices)), ids.shape, device=slots.device)
  slots[ids] = choices[picks]


def _uniform(
  func: Any, asset: SceneEntityCfg, ranges: Any, operation: str = "abs", **params: Any
) -> EventTermCfg:
  return EventTermCfg(
    func=func,
    mode="reset",
    params={
      "asset_cfg": asset,
      "operation": operation,
      "distribution": "uniform",
      "ranges": ranges,
      **params,
    },
  )


def _table_texture() -> EventTermCfg:
  return EventTermCfg(
    func=dr.mat_texid,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg(
        "table",
        material_names=(BANK_MATERIAL,),
        texture_names=(rf"{BANK_TEXTURE}[0-9]{{4}}",),
      ),
      "shared_random": False,
    },
  )


def _object_colour(
  name: str, materials: tuple[str, ...], ranges: RgbRange
) -> EventTermCfg:
  asset = (
    SceneEntityCfg(name, material_names=materials)
    if materials
    else SceneEntityCfg(name)
  )
  return _uniform(
    dr.mat_rgba if materials else dr.geom_rgba,
    asset,
    dict(enumerate(ranges)),
    axes=[0, 1, 2],
    shared_random=True,
  )


def sweep_event(entity_names: tuple[str, ...]) -> EventTermCfg:
  return EventTermCfg(
    func=sweep_colours, mode="reset", params={"entity_names": tuple(entity_names)}
  )


def scene_events(
  preset: ScenePreset,
  *,
  object_name: str,
  object_materials: tuple[str, ...],
  camera_model: str,
) -> dict[str, EventTermCfg]:
  give_every_env_its_own_background()
  light = SceneEntityCfg("table", light_names=(LIGHT,))
  camera = SceneEntityCfg("robot", camera_names=(camera_model,))
  position = CAMERA_POSITION_M[camera_model]
  rotation = (-CAMERA_ROTATION_RAD, CAMERA_ROTATION_RAD)

  events: dict[str, EventTermCfg] = {}
  if isinstance(preset.table, TextureBank):
    events["table_material"] = _table_texture()
  if preset.object_colour is not None:
    events["object_color"] = _object_colour(
      object_name, object_materials, preset.object_colour
    )
  if preset.sweep_object_colour:
    events["object_color_sweep"] = sweep_event((object_name,))
  events["light_position"] = _uniform(dr.light_pos, light, LIGHT_POSITION)
  events["light_direction"] = _uniform(dr.light_dir, light, LIGHT_DIRECTION)
  events["light_intensity"] = EventTermCfg(
    func=randomize_light_intensity,
    mode="reset",
    params={"asset_cfg": light, **LIGHT_INTENSITY, "colour": preset.light_colour},
  )
  events["camera_position"] = EventTermCfg(
    func=dr.cam_pos,
    mode="startup",
    params={
      "asset_cfg": camera,
      "operation": "add",
      "distribution": "uniform",
      "ranges": dict.fromkeys(range(3), (-position, position)),
    },
  )
  events["camera_orientation"] = EventTermCfg(
    func=dr.cam_quat,
    mode="startup",
    params={
      "asset_cfg": camera,
      "roll_range": rotation,
      "pitch_range": rotation,
      "yaw_range": rotation,
      "distribution": "uniform",
    },
  )
  events["background"] = EventTermCfg(
    func=randomize_background, mode="reset", params={"count": BACKDROPS}
  )
  return events


__all__ = ["scene_events", "sweep_event"]
