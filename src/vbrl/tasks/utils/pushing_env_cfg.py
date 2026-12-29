from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  EventTermCfg,
  MetricsTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg

from vbrl.asset_zoo.robots import RobotDefinition
from vbrl.scenes.builder import apply_scene

from . import mdp
from .geometry import Box
from .goal_marker import add_goal_markers
from .tabletop_env_cfg import make_tabletop_env_cfg, observe_through_camera

OBJECT = "object"
COMMAND = "push_goal"
OBJECT_CONTACT = "robot_object_contact"
TABLE_CONTACT = "robot_table_contact"
WORKSPACE_X = (0.2, 0.5)
WORKSPACE_Y = (-0.2, 0.2)
GOAL_POSITION_BIAS_M = 0.003
GOAL_YAW_BIAS_RAD = 0.026
CAMERA_FOVY_OFFSET_DEG = (-2.0, 2.0)


def make_pushing_env_cfg(
  robot: RobotDefinition,
  *,
  command: mdp.PushingCommandCfg,
  object_rest_height: float,
  object_geoms: str,
  object_contact: ContactSensorCfg,
  top_face_force_limit_n: float,
  play: bool,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tabletop_env_cfg(robot, gripper_action=False, play=play)
  arm = SceneEntityCfg("robot", joint_names=robot.arm_joints)
  tcp = SceneEntityCfg("robot", site_names=(robot.ee_site,))

  command.near_object_start = not play
  command.object_pose_range = command.ObjectPoseRangeCfg(
    x=WORKSPACE_X,
    y=WORKSPACE_Y,
    z=(object_rest_height, object_rest_height),
    yaw=(-math.pi, math.pi),
  )
  cfg.commands = {COMMAND: command}
  for group in cfg.observations.values():
    group.nan_policy = "sanitize"

  cfg.rewards |= {
    "at_goal_static": RewardTermCfg(
      func=mdp.at_goal_static,
      weight=0.5,
      params={"command_name": COMMAND, "asset_cfg": arm},
    ),
    "table_touch": RewardTermCfg(
      func=mdp.table_touch, weight=-1.0, params={"sensor_name": TABLE_CONTACT}
    ),
    "ee_vertical": RewardTermCfg(
      func=mdp.ee_tilt, weight=-0.1, params={"asset_cfg": tcp}
    ),
  }
  cfg.scale_rewards_by_dt = False
  cfg.metrics = {
    f"peak_{face}_face_force": MetricsTermCfg(
      func=mdp.max_contact_force_on_face,
      reduce="max",
      params={"sensor_name": object_contact.name, "vertical": face == "top"},
    )
    for face in ("top", "side")
  }
  cfg.terminations |= {
    "object_off_table": TerminationTermCfg(
      func=mdp.object_off_table, params={"object_name": OBJECT}
    ),
    "invalid_object_state": TerminationTermCfg(
      func=mdp.invalid_object_state, params={"object_name": OBJECT}
    ),
  }
  if not play:
    cfg.terminations["top_face_contact"] = TerminationTermCfg(
      func=mdp.top_face_contact,
      params={
        "sensor_name": object_contact.name,
        "min_force_n": top_face_force_limit_n,
      },
    )
  cfg.events["object_friction"] = EventTermCfg(
    func=mdp.randomize_object_table_friction,
    mode="reset",
    params={
      "mean": 0.25,
      "std": 0.10,
      "object_cfg": SceneEntityCfg(OBJECT, geom_names=object_geoms),
      "table_cfg": SceneEntityCfg("table", geom_names=("table_top",)),
    },
  )
  cfg.scene.sensors = (
    object_contact,
    ContactSensorCfg(
      name=TABLE_CONTACT,
      primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="table", entity="table"),
      fields=("found", "force"),
      reduce="maxforce",
      num_slots=1,
    ),
  )
  return cfg


def make_visual(
  cfg: ManagerBasedRlEnvCfg,
  robot: RobotDefinition,
  *,
  scene: str,
  object_xml: Path,
  goal_markers: Mapping[str, Mapping[str, Box]],
  distill: bool,
  play: bool,
) -> None:
  observe_through_camera(cfg, robot, "external", distill=distill)
  actor = cfg.observations["actor"].terms
  target = actor["target_pose"]
  actor["target_pose"] = replace(target, params={**target.params, "biased": True})

  command = cfg.commands[COMMAND]
  command.goal_markers = tuple(goal_markers)
  command.goal_position_bias = GOAL_POSITION_BIAS_M
  command.goal_yaw_bias = GOAL_YAW_BIAS_RAD
  if distill:
    cfg.terminations.pop("top_face_contact", None)

  camera = robot.cameras["external"]
  apply_scene(
    cfg, scene, object_name=OBJECT, object_xml=object_xml, camera_model=camera
  )
  add_goal_markers(cfg, goal_markers)
  if not play:
    cfg.events["camera_fovy"] = EventTermCfg(
      func=mdp.dr.cam_fovy,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", camera_names=(camera,)),
        "operation": "add",
        "ranges": CAMERA_FOVY_OFFSET_DEG,
      },
    )


__all__ = [
  "COMMAND",
  "OBJECT",
  "OBJECT_CONTACT",
  "WORKSPACE_X",
  "WORKSPACE_Y",
  "make_pushing_env_cfg",
  "make_visual",
]
