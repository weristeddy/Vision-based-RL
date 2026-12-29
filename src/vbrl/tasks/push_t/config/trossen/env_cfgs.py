from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from vbrl.asset_zoo.objects import PUSH_T_XML
from vbrl.asset_zoo.robots import WXAI
from vbrl.scenes.builder import apply_scene
from vbrl.tasks.push_t.goal_marker import GOAL_MARKER, goal_outline
from vbrl.tasks.push_t.push_t_env_cfg import make_push_t_env_cfg
from vbrl.tasks.utils.pushing_env_cfg import OBJECT, make_visual


def trossen_push_t_state_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_push_t_env_cfg(WXAI, play=play)
  apply_scene(cfg, "default", object_name=OBJECT, object_xml=PUSH_T_XML)
  return cfg


def trossen_push_t_visual_env_cfg(
  *, scene: str = "real_texture_wood", distill: bool = True, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg = make_push_t_env_cfg(WXAI, play=play)
  make_visual(
    cfg,
    WXAI,
    scene=scene,
    object_xml=PUSH_T_XML,
    goal_markers={GOAL_MARKER: goal_outline()},
    distill=distill,
    play=play,
  )
  return cfg


__all__ = ["trossen_push_t_state_env_cfg", "trossen_push_t_visual_env_cfg"]
