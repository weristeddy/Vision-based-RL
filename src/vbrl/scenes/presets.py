from __future__ import annotations

import colorsys
import random
import re
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from vbrl.asset_zoo.textures import AMBIENTCG_DIR, TEXTURES_DIR

Rgb = tuple[float, float, float]
RgbRange = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]

TABLE_HALF_EXTENTS = (0.5075, 0.4875, 0.02)
TABLE_CENTER = (0.4125, 0.0, -0.02)

TEXTURE_BANK_SIZE = 768
TEXTURE_BANK_SEED = 170306909
WOOD_FAMILIES = ("Wood", "WoodFloor", "Planks", "WoodSiding")

ANY_COLOUR: RgbRange = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
RIG_OBJECT_COLOUR: RgbRange = ((0.14, 0.36), (0.04, 0.11), (0.0, 0.03))
RIG_GOAL_COLOUR: RgbRange = ((0.085, 0.16), (0.115, 0.21), (0.035, 0.07))
SWAPPED_OBJECT_COLOUR: RgbRange = ((0.12, 0.12), (0.16, 0.16), (0.05, 0.05))
SWAPPED_GOAL_COLOUR: RgbRange = ((0.25, 0.25), (0.075, 0.075), (0.015, 0.015))
OOD_LIGHT_COLOUR: Rgb = (0.08, 0.40, 0.45)

SWEEP_HUES = 15
SWEEP_SHADES = 16
SWEEP_COLOURS = (SWEEP_HUES + 1) * SWEEP_SHADES


@dataclass(frozen=True)
class TableImage:
  name: str
  image: Path
  rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
  roughness: float | None = None
  specular: float | None = None


@dataclass(frozen=True)
class TextureBank:
  families: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenePreset:
  table: TableImage | TextureBank | None = None
  object_colour: RgbRange | None = None
  goal_colour: RgbRange | None = None
  light_colour: Rgb | None = None
  sweep_object_colour: bool = False
  sweep_goal_colour: bool = False


REAL_TABLE = TableImage(
  "real_table",
  TEXTURES_DIR / "real_table" / "real_table_color.png",
  rgba=(0.593, 0.488, 0.363, 1.0),
  roughness=0.93,
  specular=0.02,
)
WOOD049 = TableImage("wood049_table", AMBIENTCG_DIR / "Wood049_Color.png")
MARBLE019 = TableImage(
  "marble019_table", AMBIENTCG_DIR / "Marble019_Color.png", rgba=(0.37, 0.37, 0.37, 1.0)
)

_REFERENCE = ScenePreset(
  table=WOOD049, object_colour=RIG_OBJECT_COLOUR, goal_colour=RIG_GOAL_COLOUR
)

SCENES: dict[str, ScenePreset] = {
  "default": ScenePreset(),
  "real_texture": ScenePreset(table=TextureBank(), object_colour=ANY_COLOUR),
  "real_texture_wood": ScenePreset(
    table=TextureBank(WOOD_FAMILIES), object_colour=RIG_OBJECT_COLOUR
  ),
  "wood049": _REFERENCE,
  "real_table": replace(_REFERENCE, table=REAL_TABLE),
  "marble019": replace(_REFERENCE, table=MARBLE019),
  "ood_light": replace(_REFERENCE, light_colour=OOD_LIGHT_COLOUR),
  "colour_swap": replace(
    _REFERENCE, object_colour=SWAPPED_OBJECT_COLOUR, goal_colour=SWAPPED_GOAL_COLOUR
  ),
  "object_color_sweep": replace(_REFERENCE, sweep_object_colour=True),
  "goal_color_sweep": replace(_REFERENCE, sweep_goal_colour=True),
}
COLOUR_SWEEP_SCENES = ("object_color_sweep", "goal_color_sweep")
EVALUATION_SCENES = (
  "wood049",
  "real_table",
  "marble019",
  "ood_light",
  "colour_swap",
  *COLOUR_SWEEP_SCENES,
)


def get_preset(name: str) -> ScenePreset:
  if name not in SCENES:
    raise ValueError(f"Unknown scene {name!r}; choose from {', '.join(SCENES)}.")
  return SCENES[name]


def sweep_index(env_index: int, num_envs: int) -> int:
  return env_index * SWEEP_COLOURS // num_envs


def sweep_rgb(index: int) -> Rgb:
  hue, shade = divmod(index, SWEEP_SHADES)
  level = shade / (SWEEP_SHADES - 1)
  if hue == SWEEP_HUES:
    return (level, level, level)
  return colorsys.hls_to_rgb(hue / SWEEP_HUES, 0.1 + 0.8 * level, 1.0)


@cache
def bank_images(families: tuple[str, ...] = ()) -> tuple[Path, ...]:
  images = sorted(AMBIENTCG_DIR.glob("*.png"))
  if families:
    images = [i for i in images if re.match("[A-Za-z]+", i.name).group() in families]
  if len(images) > TEXTURE_BANK_SIZE:
    chosen = random.Random(TEXTURE_BANK_SEED).sample(
      range(len(images)), TEXTURE_BANK_SIZE
    )
    images = [images[i] for i in sorted(chosen)]
  return tuple(images)


__all__ = [
  "COLOUR_SWEEP_SCENES",
  "EVALUATION_SCENES",
  "SCENES",
  "SWEEP_COLOURS",
  "TABLE_CENTER",
  "TABLE_HALF_EXTENTS",
  "RgbRange",
  "ScenePreset",
  "TableImage",
  "TextureBank",
  "bank_images",
  "get_preset",
  "sweep_index",
  "sweep_rgb",
]
