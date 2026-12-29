from __future__ import annotations

import copy

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from vbrl.asset_zoo.robots import CameraView, RobotDefinition

from . import mdp
from .camera import FLOOR_GROUP, add_rgb_camera

DECIMATION = 10
ARM_ACTION_SCALE = 0.025
WRIST_ROLL_ACTION_SCALE = 0.02
RAMP_S = 0.05
HOME_NOISE_RAD = 0.02
ENV_SPACING_M = 1.2
FLOOR_HEIGHT_M = -0.041


def _lower_floor(spec: mujoco.MjSpec) -> None:
  for geom in spec.geoms:
    if geom.name.endswith("terrain"):
      geom.group = FLOOR_GROUP
      geom.pos = (0.0, 0.0, FLOOR_HEIGHT_M)


def make_tabletop_env_cfg(
  robot: RobotDefinition, *, gripper_action: bool, play: bool
) -> ManagerBasedRlEnvCfg:
  cfg = make_lift_cube_env_cfg()
  arm = SceneEntityCfg("robot", joint_names=robot.arm_joints)
  tcp = SceneEntityCfg("robot", site_names=(robot.ee_site,))

  cfg.scene.entities = {
    "robot": robot.make_entity_cfg(closed_gripper=not gripper_action)
  }
  cfg.scene.sensors = ()
  cfg.scene.num_envs = 1 if play else 1024
  cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane", lights=())
  cfg.scene.env_spacing = ENV_SPACING_M
  cfg.scene.spec_fn = _lower_floor

  for group in ("actor", "critic"):
    cfg.observations[group].terms = {
      "qpos": ObservationTermCfg(func=mdp.qpos),
      "qvel": ObservationTermCfg(func=mdp.qvel),
      "target_qpos": ObservationTermCfg(func=mdp.target_qpos),
      "tcp_pose": ObservationTermCfg(func=mdp.tcp_pose, params={"asset_cfg": tcp}),
    }

  gripper = (robot.gripper_joint,) if gripper_action else ()
  cfg.actions = {
    "joint_pos": mdp.TargetRelativeJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(*robot.arm_joints, *gripper),
      scale=dict.fromkeys(robot.arm_joints, ARM_ACTION_SCALE),
      wrist_roll_scale=WRIST_ROLL_ACTION_SCALE,
      absolute_names=gripper,
      ramp_s=RAMP_S,
      preserve_order=True,
    )
  }

  cfg.events = {
    "reset_base": cfg.events["reset_base"],
    "reset_table_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {},
        "velocity_range": {},
        "asset_cfg": SceneEntityCfg("table"),
      },
    ),
    "reset_robot_joints": cfg.events["reset_robot_joints"],
    "arm_joint_position_noise": EventTermCfg(
      func=mdp.reset_joints_with_gaussian_offset,
      mode="reset",
      params={"position_std": HOME_NOISE_RAD, "asset_cfg": arm},
    ),
    "fingertip_friction_slide": EventTermCfg(
      func=mdp.dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=robot.fingertip_geoms),
        "operation": "abs",
        "distribution": "uniform",
        "axes": [0],
        "ranges": (0.3, 1.5),
      },
    ),
  }
  cfg.rewards = {
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_vel_l2": RewardTermCfg(
      func=mdp.joint_vel_l2, weight=-0.05, params={"asset_cfg": arm}
    ),
  }
  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "nan_detection": TerminationTermCfg(func=mdp.nan_detection),
  }
  cfg.commands = {}
  cfg.curriculum = {}
  cfg.seed = 0
  cfg.decimation = DECIMATION
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    entity_name="robot",
    max_extra_envs=0,
    distance=1.45,
    elevation=-42.0,
    azimuth=170.0,
    width=640,
    height=480,
  )
  return cfg


def observe_through_camera(
  cfg: ManagerBasedRlEnvCfg,
  robot: RobotDefinition,
  view: CameraView,
  *,
  distill: bool,
  hidden_terms: tuple[str, ...] = ("obj_pose",),
) -> None:
  if distill:
    cfg.observations["teacher"] = copy.deepcopy(cfg.observations["actor"])
  for name in hidden_terms:
    del cfg.observations["actor"].terms[name]
  add_rgb_camera(cfg, robot, view)


__all__ = ["RAMP_S", "make_tabletop_env_cfg", "observe_through_camera"]
