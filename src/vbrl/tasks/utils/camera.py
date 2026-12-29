from __future__ import annotations

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg

from vbrl.asset_zoo.robots import CameraView, RobotDefinition

IMAGE_SIZE = 224
SCENE_GROUP = 0
FLOOR_GROUP = 1
VISUAL_GROUP = 2


def camera_rgb_uint8(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  return env.scene[sensor_name].data.rgb.permute(0, 3, 1, 2)


def add_rgb_camera(
  cfg: ManagerBasedRlEnvCfg, robot: RobotDefinition, view: CameraView
) -> None:
  name = robot.cameras[view]
  cfg.scene.sensors += (
    CameraSensorCfg(
      name=name,
      camera_name=f"robot/{name}",
      height=IMAGE_SIZE,
      width=IMAGE_SIZE,
      data_types=("rgb",),
      enabled_geom_groups=(SCENE_GROUP, VISUAL_GROUP),
      use_shadows=True,
      use_textures=True,
    ),
  )
  recorded = (SCENE_GROUP, FLOOR_GROUP, VISUAL_GROUP)
  cfg.viewer.geom_group = tuple(int(g in recorded) for g in range(mujoco.mjNGROUP))
  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      f"{name}_rgb": ObservationTermCfg(
        func=camera_rgb_uint8, params={"sensor_name": name}
      )
    },
    enable_corruption=False,
  )


__all__ = ["FLOOR_GROUP", "IMAGE_SIZE", "add_rgb_camera", "camera_rgb_uint8"]
