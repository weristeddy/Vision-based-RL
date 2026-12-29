from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
  from mjlab.entity import EntityCfg

CameraView = Literal["wrist", "external"]


@dataclass(frozen=True)
class RobotDefinition:
  xml: Path
  make_entity_cfg: Callable[..., EntityCfg]
  home_joint_pos: Mapping[str, float]
  arm_joints: tuple[str, ...]
  gripper_joint: str
  gripper_body: str
  fingertip_geoms: str
  ee_site: str
  cameras: Mapping[CameraView, str]


__all__ = ["CameraView", "RobotDefinition"]
