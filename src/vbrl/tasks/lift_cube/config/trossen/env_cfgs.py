from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from vbrl.asset_zoo.objects import CUBE_XML
from vbrl.asset_zoo.robots import WXAI
from vbrl.scenes.builder import apply_scene
from vbrl.tasks.lift_cube.lift_cube_env_cfg import OBJECT, make_lift_cube_env_cfg
from vbrl.tasks.utils.tabletop_env_cfg import observe_through_camera


def trossen_lift_cube_state_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_lift_cube_env_cfg(WXAI, play=play)
  apply_scene(cfg, "default", object_name=OBJECT, object_xml=CUBE_XML)
  return cfg


def trossen_lift_cube_visual_env_cfg(
  *, scene: str = "real_texture_wood", distill: bool = True, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg = make_lift_cube_env_cfg(WXAI, play=play)
  observe_through_camera(cfg, WXAI, "wrist", distill=distill)
  apply_scene(
    cfg,
    scene,
    object_name=OBJECT,
    object_xml=CUBE_XML,
    camera_model=WXAI.cameras["wrist"],
  )
  return cfg


__all__ = ["trossen_lift_cube_state_env_cfg", "trossen_lift_cube_visual_env_cfg"]
