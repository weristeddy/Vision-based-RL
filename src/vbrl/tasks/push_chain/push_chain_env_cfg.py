from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg

from vbrl.asset_zoo.robots import RobotDefinition
from vbrl.tasks.utils.pushing_env_cfg import (
  COMMAND,
  OBJECT,
  OBJECT_CONTACT,
  make_pushing_env_cfg,
)

from . import mdp
from .geometry import REST_HEIGHT, center_link


def make_push_chain_env_cfg(
  robot: RobotDefinition, *, num_links: int, play: bool = False
) -> ManagerBasedRlEnvCfg:
  goal = {"command_name": COMMAND}
  root_body = f"push_chain_link{center_link(num_links)}"

  cfg = make_pushing_env_cfg(
    robot,
    command=mdp.PushChainCommandCfg(
      entity_name=OBJECT, ee_site=robot.ee_site, num_links=num_links
    ),
    object_rest_height=REST_HEIGHT,
    object_geoms=r"push_chain_link\d+_.*_collision",
    object_contact=ContactSensorCfg(
      name=OBJECT_CONTACT,
      primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=root_body, entity=OBJECT),
      fields=("found", "force", "normal"),
      reduce="maxforce",
      num_slots=4,
    ),
    top_face_force_limit_n=0.0,
    play=play,
  )
  for group in cfg.observations.values():
    group.terms |= {
      "target_pose": ObservationTermCfg(func=mdp.target_pose, params=goal),
      "obj_pose": ObservationTermCfg(func=mdp.chain_pose, params=goal),
    }
  cfg.observations["critic"].terms |= {
    "chain_errors": ObservationTermCfg(func=mdp.chain_errors, params=goal),
    "link_overlaps": ObservationTermCfg(func=mdp.link_overlaps, params=goal),
    "tcp_to_chain": ObservationTermCfg(func=mdp.tcp_to_chain, params=goal),
  }
  cfg.rewards["dense"] = RewardTermCfg(
    func=mdp.chain_dense_reward, weight=1.0, params=goal
  )
  hinges = SceneEntityCfg(OBJECT, joint_names=r"push_chain_hinge\d")
  cfg.events["hinge_friction"] = EventTermCfg(
    func=mdp.dr.joint_friction,
    mode="reset",
    params={
      "asset_cfg": hinges,
      "operation": "scale",
      "distribution": "log_uniform",
      "ranges": (0.25, 2.5),
    },
  )
  cfg.events["hinge_damping"] = EventTermCfg(
    func=mdp.dr.joint_damping,
    mode="reset",
    params={
      "asset_cfg": hinges,
      "operation": "scale",
      "distribution": "uniform",
      "ranges": (0.5, 2.0),
    },
  )
  cfg.sim.nconmax = 128
  cfg.episode_length_s = 15.0
  return cfg


__all__ = ["make_push_chain_env_cfg"]
