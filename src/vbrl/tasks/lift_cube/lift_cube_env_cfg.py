from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  CurriculumTermCfg,
  EventTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg

from vbrl.asset_zoo.robots import RobotDefinition
from vbrl.tasks.utils.tabletop_env_cfg import make_tabletop_env_cfg

from . import mdp

OBJECT = "cube"
COMMAND = "lift_goal"
TABLE_CONTACT = "gripper_table_contact"
STEPS_PER_ITERATION = 24
POSTURE_START_ITERATION = 500


def make_lift_cube_env_cfg(
  robot: RobotDefinition, *, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg = make_tabletop_env_cfg(robot, gripper_action=True, play=play)
  arm = SceneEntityCfg("robot", joint_names=robot.arm_joints)
  tcp = SceneEntityCfg("robot", site_names=(robot.ee_site,))
  object_and_goal = {"command_name": COMMAND, "object_name": OBJECT}

  cfg.commands = {
    COMMAND: mdp.TcpLiftingCommandCfg(
      entity_name=OBJECT,
      ee_site=robot.ee_site,
      gripper_joint=robot.gripper_joint,
      resampling_time_range=(1.0e9, 1.0e9) if play else (8.0, 12.0),
      debug_vis=True,
      difficulty="dynamic",
      object_pose_range=mdp.LiftingCommandCfg.ObjectPoseRangeCfg(z=(0.02, 0.05)),
    )
  }
  for group in cfg.observations.values():
    group.terms |= {
      "goal_position": ObservationTermCfg(
        func=mdp.target_position, params={"command_name": COMMAND, "asset_cfg": tcp}
      ),
      "obj_pose": ObservationTermCfg(func=mdp.obj_pose, params={"object_name": OBJECT}),
    }
  cfg.observations["critic"].terms |= {
    "ee_to_cube": ObservationTermCfg(
      func=mdp.ee_to_object_distance, params={"object_name": OBJECT, "asset_cfg": tcp}
    ),
    "cube_to_goal": ObservationTermCfg(
      func=mdp.object_to_goal_distance, params=object_and_goal
    ),
  }

  cfg.rewards |= {
    "lift": RewardTermCfg(
      func=mdp.staged_position_reward,
      weight=1.0,
      params={
        **object_and_goal,
        "reaching_std": 0.2,
        "bringing_std": 0.3,
        "asset_cfg": tcp,
      },
    ),
    "lift_precise": RewardTermCfg(
      func=mdp.bring_object_reward, weight=1.0, params={**object_and_goal, "std": 0.05}
    ),
    "posture": RewardTermCfg(
      func=mdp.posture, weight=0.0, params={"asset_cfg": arm, "std": {".*": 0.5}}
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
  }
  cfg.rewards["action_rate_l2"].weight = -0.1
  if not play:
    cfg.curriculum["posture_weight"] = CurriculumTermCfg(
      func=mdp.reward_weight_from_step,
      params={
        "reward_name": "posture",
        "step": POSTURE_START_ITERATION * STEPS_PER_ITERATION,
        "weight": 1.0,
      },
    )

  cfg.scene.sensors = (
    ContactSensorCfg(
      name=TABLE_CONTACT,
      primary=ContactMatch(mode="subtree", pattern=robot.gripper_body, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="table", entity="table"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  cfg.terminations["gripper_table_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": TABLE_CONTACT, "force_threshold": 10.0},
  )
  for name, axis, ranges in (
    ("fingertip_friction_spin", 1, (1e-4, 2e-2)),
    ("fingertip_friction_roll", 2, (1e-5, 5e-3)),
  ):
    cfg.events[name] = EventTermCfg(
      func=mdp.dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=robot.fingertip_geoms),
        "operation": "abs",
        "distribution": "log_uniform",
        "axes": [axis],
        "ranges": ranges,
      },
    )
  cfg.episode_length_s = 20.0
  return cfg


__all__ = ["OBJECT", "STEPS_PER_ITERATION", "make_lift_cube_env_cfg"]
