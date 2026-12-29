from __future__ import annotations

import random

import mujoco

from vbrl.asset_zoo.textures import UNIT_BOX_UV_MESH

from .presets import (
  TABLE_CENTER,
  TABLE_HALF_EXTENTS,
  ScenePreset,
  TableImage,
  bank_images,
)

LIGHT = "sun"
BANK_MATERIAL = "ambientcg_table_material"
BANK_TEXTURE = "ambientcg_table_texture_"
BACKDROPS = 32
BACKDROP_WIDTH = 64
BACKDROP_LUMINANCE = (0.004, 0.35)
BACKDROP_WARMTH = (-0.12, 0.30)


def _add_light(spec: mujoco.MjSpec) -> None:
  spec.worldbody.add_light(
    name=LIGHT,
    pos=(0.12, -0.35, 1.35),
    dir=(0.18, 0.28, -1.0),
    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    diffuse=(0.88, 0.84, 0.78),
    ambient=(0.10, 0.10, 0.10),
    specular=(0.08, 0.08, 0.08),
    intensity=0.65,
    castshadow=True,
  )


def _backdrop_colour(rng: random.Random) -> tuple[float, float, float]:
  low, high = BACKDROP_LUMINANCE
  level = low + (high - low) * rng.random() ** 2
  tilt = rng.uniform(*BACKDROP_WARMTH)
  red, green, blue = (
    min(1.0, max(0.0, level * scale)) for scale in (1.0 + tilt, 1.0, 1.0 - tilt)
  )
  return red, green, blue


def _add_backdrops(spec: mujoco.MjSpec) -> None:
  rng = random.Random(0)
  for index in range(BACKDROPS):
    spec.add_texture(
      name=f"backdrop_{index}",
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      width=BACKDROP_WIDTH,
      height=BACKDROP_WIDTH * 6,
      rgb1=_backdrop_colour(rng),
      rgb2=_backdrop_colour(rng),
    )


def _add_material(
  spec: mujoco.MjSpec, name: str, texture: str, **properties: object
) -> str:
  material = spec.add_material(
    name=name, texrepeat=(1.0, 1.0), texuniform=False, **properties
  )
  material.textures = ["", texture] + [""] * 8
  return name


def _add_table_material(spec: mujoco.MjSpec, preset: ScenePreset) -> str:
  table = preset.table
  if isinstance(table, TableImage):
    images = {f"{table.name}_texture": table.image}
    name = f"{table.name}_material"
    look = {
      "rgba": table.rgba,
      "roughness": table.roughness,
      "specular": table.specular,
    }
  else:
    images = {
      f"{BANK_TEXTURE}{index:04d}": image
      for index, image in enumerate(bank_images(table.families))
    }
    name, look = BANK_MATERIAL, {"rgba": (1.0, 1.0, 1.0, 1.0)}
  for texture, image in images.items():
    spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(image))
  look = {key: value for key, value in look.items() if value is not None}
  return _add_material(spec, name, next(iter(images)), **look)


def table_spec(preset: ScenePreset) -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  _add_light(spec)
  _add_backdrops(spec)
  table = spec.worldbody.add_body(name="table")
  table.add_geom(
    name="table_top",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=TABLE_HALF_EXTENTS,
    pos=TABLE_CENTER,
    solref=(0.01, 1.0),
    solimp=(0.95, 0.99, 0.0002, 0.5, 2.0),
    rgba=(0.45, 0.45, 0.45, 1.0),
    group=0 if preset.table is None else 5,
  )
  if preset.table is not None:
    spec.add_mesh(
      name="table_top_visual_mesh",
      file=str(UNIT_BOX_UV_MESH),
      scale=TABLE_HALF_EXTENTS,
    )
    table.add_geom(
      name="table_top_visual",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname="table_top_visual_mesh",
      pos=TABLE_CENTER,
      material=_add_table_material(spec, preset),
      contype=0,
      conaffinity=0,
      mass=0.0,
    )
  return spec


__all__ = ["BACKDROPS", "BANK_MATERIAL", "BANK_TEXTURE", "LIGHT", "table_spec"]
