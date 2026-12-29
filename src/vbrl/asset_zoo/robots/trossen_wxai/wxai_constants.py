from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from vbrl.asset_zoo.robots.definition import RobotDefinition

if TYPE_CHECKING:
  import mujoco
  from mjlab.entity import EntityCfg

WXAI_XML = Path(__file__).resolve().parent / "xmls" / "wxai_measured.xml"

ARM_JOINTS = tuple(f"joint_{i}" for i in range(6))
GRIPPER_JOINT = "left_carriage_joint"
GRIPPER_JOINTS = ("right_carriage_joint", GRIPPER_JOINT)
HOME_JOINT_POS = {
  "joint_0": 0.0,
  "joint_1": 1.33,
  "joint_2": 1.42,
  "joint_3": -1.30,
  "joint_4": 0.0,
  "joint_5": 0.0,
  "right_carriage_joint": 0.022,
  "left_carriage_joint": 0.022,
}
MOUNT_PLATE_THICKNESS_M = 0.005
SOFT_JOINT_LIMIT_FACTOR = 0.9
COMMAND_DELAY_PHYSICS_STEPS = (5, 11)
COMMAND_DELAY_UPDATE_PERIOD = 10


def get_wxai_spec() -> mujoco.MjSpec:
  import mujoco

  return mujoco.MjSpec.from_file(str(WXAI_XML))


def get_wxai_robot_cfg(*, closed_gripper: bool = False) -> EntityCfg:
  from mjlab.actuator import XmlActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  joint_pos = dict(HOME_JOINT_POS)
  if closed_gripper:
    joint_pos.update(dict.fromkeys(GRIPPER_JOINTS, 0.0))
  delay = {
    "delay_min_lag": COMMAND_DELAY_PHYSICS_STEPS[0],
    "delay_max_lag": COMMAND_DELAY_PHYSICS_STEPS[1],
    "delay_update_period": COMMAND_DELAY_UPDATE_PERIOD,
  }
  return EntityCfg(
    spec_fn=get_wxai_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, MOUNT_PLATE_THICKNESS_M),
      joint_pos=joint_pos,
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        XmlActuatorCfg(target_names_expr=("joint_[0-5]",), **delay),
        XmlActuatorCfg(target_names_expr=(GRIPPER_JOINT,), **delay),
      ),
      soft_joint_pos_limit_factor=SOFT_JOINT_LIMIT_FACTOR,
    ),
  )


WXAI = RobotDefinition(
  xml=WXAI_XML,
  make_entity_cfg=get_wxai_robot_cfg,
  home_joint_pos=HOME_JOINT_POS,
  arm_joints=ARM_JOINTS,
  gripper_joint=GRIPPER_JOINT,
  gripper_body="link_6",
  fingertip_geoms="gripper_(left|right)_pad",
  ee_site="ee_site",
  cameras={"wrist": "cam", "external": "external_cam"},
)

__all__ = ["WXAI", "WXAI_XML", "get_wxai_robot_cfg"]
