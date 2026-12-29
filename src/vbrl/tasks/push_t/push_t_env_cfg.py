from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from vbrl.asset_zoo.robots import RobotDefinition
from vbrl.tasks.utils.pushing_env_cfg import (
  COMMAND,
  OBJECT,
  OBJECT_CONTACT,
  WORKSPACE_X,
  WORKSPACE_Y,
  make_pushing_env_cfg,
)

from . import mdp
from .geometry import HALF_HEIGHT, REST_HEIGHT


def make_push_t_env_cfg(
  robot: RobotDefinition, *, play: bool = False
) -> ManagerBasedRlEnvCfg:
  tcp = SceneEntityCfg("robot", site_names=(robot.ee_site,))
  goal = {"command_name": COMMAND}
  object_and_goal = {"object_name": OBJECT, **goal}

  cfg = make_pushing_env_cfg(
    robot,
    command=mdp.PushTCommandCfg(
      entity_name=OBJECT,
      target_position_range=mdp.PushTCommandCfg.TargetPositionRangeCfg(
        x=WORKSPACE_X, y=WORKSPACE_Y, z=(HALF_HEIGHT, HALF_HEIGHT)
      ),
    ),
    object_rest_height=REST_HEIGHT,
    object_geoms="push_t_(crossbar|stem)_collision",
    object_contact=ContactSensorCfg(
      name=OBJECT_CONTACT,
      primary=ContactMatch(mode="subtree", pattern=robot.gripper_body, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="push_t", entity=OBJECT),
      fields=("found", "force", "normal"),
      reduce="maxforce",
      num_slots=1,
    ),
    top_face_force_limit_n=1.0,
    play=play,
  )
  for group in cfg.observations.values():
    group.terms |= {
      "target_pose": ObservationTermCfg(func=mdp.target_pose, params=goal),
      "obj_pose": ObservationTermCfg(func=mdp.obj_pose, params={"object_name": OBJECT}),
    }
  cfg.observations["critic"].terms |= {
    "relative_yaw": ObservationTermCfg(func=mdp.relative_yaw, params=goal),
    "object_to_goal": ObservationTermCfg(
      func=mdp.object_to_goal_distance, params=object_and_goal
    ),
    "ee_to_object": ObservationTermCfg(
      func=mdp.ee_to_object_distance, params={"object_name": OBJECT, "asset_cfg": tcp}
    ),
  }
  cfg.rewards["dense"] = RewardTermCfg(
    func=mdp.push_t_dense_reward, weight=1.0, params={**goal, "asset_cfg": tcp}
  )
  cfg.episode_length_s = 10.0
  return cfg


__all__ = ["make_push_t_env_cfg"]
