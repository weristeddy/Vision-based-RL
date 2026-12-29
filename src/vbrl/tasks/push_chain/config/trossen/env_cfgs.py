from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from vbrl.asset_zoo.objects import push_chain_xml
from vbrl.asset_zoo.robots import WXAI
from vbrl.scenes.builder import apply_scene
from vbrl.tasks.push_chain.goal_marker import goal_outlines
from vbrl.tasks.push_chain.push_chain_env_cfg import make_push_chain_env_cfg
from vbrl.tasks.utils.pushing_env_cfg import OBJECT, make_visual


def trossen_push_chain_state_env_cfg(
  *, num_links: int, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg = make_push_chain_env_cfg(WXAI, num_links=num_links, play=play)
  apply_scene(cfg, "default", object_name=OBJECT, object_xml=push_chain_xml(num_links))
  return cfg


def trossen_push_chain_visual_env_cfg(
  *,
  num_links: int = 3,
  scene: str = "real_texture_wood",
  image_goal: bool = False,
  distill: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_push_chain_env_cfg(WXAI, num_links=num_links, play=play)
  make_visual(
    cfg,
    WXAI,
    scene=scene,
    object_xml=push_chain_xml(num_links),
    goal_markers=goal_outlines(num_links),
    distill=distill,
    play=play,
  )
  if image_goal:
    del cfg.observations["actor"].terms["target_pose"]
  return cfg


__all__ = ["trossen_push_chain_state_env_cfg", "trossen_push_chain_visual_env_cfg"]
