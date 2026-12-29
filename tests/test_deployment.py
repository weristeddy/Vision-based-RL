from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("cv2", reason="uv sync --extra deploy")

from mjlab.envs import ManagerBasedRlEnv

from vbrl.asset_zoo.robots import WXAI
from vbrl.deployment.config import ControlCfg, load_task
from vbrl.deployment.keyboard import move_goal
from vbrl.deployment.loop import execute
from vbrl.deployment.policy import Policy
from vbrl.paths import REPO_ROOT
from vbrl.rig.measure import Measurement
from vbrl.rig.view import CALIBRATION_FILE, ExternalView
from vbrl.runtime import play_env_cfg
from vbrl.training.runner import policy_metadata

CONFIGS = REPO_ROOT / "configs/deployment"
CONTROL = ControlCfg(control_hz=20.0, ramp_s=0.05)
GOALS = {"LiftCube": [0.4, 0.1, 0.3], "PushT": [0.35, -0.1, 0.7]}
RIGHT_FINGER = list(WXAI.home_joint_pos).index("right_carriage_joint")
METADATA = {
  "run_path": "test",
  "joint_names": ",".join(WXAI.home_joint_pos),
  "default_joint_pos": "0,1.33,1.42,-1.3,0,0,0.022,0.022",
  "observation_names": "qpos,qvel,target_qpos,tcp_pose,goal_position",
  "action_scale": "0.025,0.025,0.025,0.025,0.025,0.02,1.0",
  "target_low": "-2.7,0.1,0.1,-1.4,-1.4,-2.8,0.0",
  "target_high": "2.7,2.9,2.2,1.4,1.4,2.8,0.04",
  "absolute_joints": "left_carriage_joint",
  "clip_actions": "1.0",
  "control_hz": "20.0",
  "ramp_s": "0.05",
}


class Session:
  def __init__(self, metadata: dict[str, str], action: Any) -> None:
    self.metadata, self.action = metadata, np.array(action, dtype=np.float32)

  def get_modelmeta(self) -> SimpleNamespace:
    return SimpleNamespace(custom_metadata_map=self.metadata)

  def run(self, _names: None, observation: dict[str, np.ndarray]) -> list[np.ndarray]:
    self.observation = observation
    return [self.action[None]]


class Arm:
  def __init__(self) -> None:
    self.sent: list[np.ndarray] = []

  def read(self) -> tuple[np.ndarray, np.ndarray]:
    return np.array([0.0, 1.33, 1.42, -1.3, 0.0, 0.0, 0.022]), np.zeros(7)

  def command(self, target: np.ndarray) -> np.ndarray:
    self.sent.append(target)
    return target


class Camera:
  def frame(self) -> tuple[np.ndarray, float]:
    return np.zeros((224, 224, 3), np.uint8), 10.0


def test_task_files_and_goals() -> None:
  for task in ("lift_cube", "push_t", "push_chain"):
    assert load_task(CONFIGS / f"{task}.yaml").task == task
  task = load_task(CONFIGS / "lift_cube.yaml")
  assert task.goal("1") == task.goals[0]
  assert task.goal("0.4,0.1,0.3") == [0.4, 0.1, 0.3]
  with pytest.raises(ValueError, match="training range"):
    task.goal("0.4,0.1,0.9")


def test_a_policy_refuses_a_different_control_rate() -> None:
  Policy(Session(METADATA, np.zeros(7)), GOALS["LiftCube"], CONTROL)
  with pytest.raises(ValueError, match="control_hz"):
    Policy(
      Session(METADATA | {"control_hz": "50"}, np.zeros(7)), GOALS["LiftCube"], CONTROL
    )


def test_arrow_keys_move_the_goal_inside_the_training_range() -> None:
  goal = move_goal(np.array([0.4, 0.0, 0.39]), "\x1b[A\x1bOA\x1b[D")
  np.testing.assert_allclose(goal, [0.4, 0.02, 0.4])


@pytest.mark.parametrize("dry_run", [True, False])
def test_execute_records_and_commands(dry_run: bool) -> None:
  arm, policy = Arm(), Policy(Session(METADATA, np.ones(7)), [0.4, 0.0, 0.3], CONTROL)
  cameras = {"wrist": Camera()}
  trace = execute(arm, policy, cameras, "wrist", CONTROL, steps=3, dry_run=dry_run)
  assert len(arm.sent) == (0 if dry_run else 3)
  np.testing.assert_allclose(np.diff(trace["target"][:, 0]), 0.025)
  assert trace["wrist_frames"].shape == (3, 224, 224, 3)


@pytest.mark.sim
@pytest.mark.parametrize("task", GOALS)
def test_policy_observes_and_acts_as_in_simulation(task: str) -> None:
  task_id = f"Mjlab-{task}-WoodTable-NatureCnn-FlattenRelu-Trossen"
  cfg = play_env_cfg(task_id, num_envs=1)
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg, "cuda:0")
  observations, _ = env.reset()

  def text(value: Any) -> str:
    return ",".join(map(str, value)) if isinstance(value, list) else str(value)

  metadata = {name: text(v) for name, v in policy_metadata(env, "test", 1.0).items()}
  action = np.linspace(-1.0, 1.0, env.action_manager.total_action_dim)
  command = env.command_manager.get_term(
    "lift_goal" if task == "LiftCube" else "push_goal"
  )
  policy = Policy(Session(metadata, action), GOALS[task], CONTROL)
  robot = env.scene["robot"].data
  names = [*WXAI.arm_joints, WXAI.gripper_joint]
  joints = [env.scene["robot"].joint_names.index(name) for name in names]

  def measured() -> tuple[np.ndarray, np.ndarray]:
    return tuple(
      value[0, joints].cpu().numpy().astype(float)
      for value in (robot.joint_pos, robot.joint_vel)
    )

  known = np.ones(observations["actor"].shape[1], dtype=bool)
  known[[RIGHT_FINGER, RIGHT_FINGER + 8]] = False
  if task == "PushT":
    known[-5:] = False
  policy.target = measured()[0]
  for _ in range(5):
    actor = observations["actor"][0].cpu().numpy()
    if task == "LiftCube":
      policy.goal = (command.target_pos[0] - robot.root_link_pos_w[0]).cpu().numpy()
    image = (observations["camera"][0].permute(1, 2, 0) * 255).byte().cpu().numpy()
    target = policy.act(*measured(), image)
    observed = policy.session.observation["obs"][0]
    np.testing.assert_allclose(observed[known], actor[known], atol=2e-3)
    action_tensor = torch.tensor(action[None], dtype=torch.float, device=env.device)
    observations = env.step(action_tensor)[0]
    simulated = env.action_manager.get_term("joint_pos").target[0].cpu().numpy()
    np.testing.assert_allclose(target[: len(simulated)], simulated, atol=1e-3)
  env.close()


def test_simulated_cameras_match_the_calibration() -> None:
  model = mujoco.MjModel.from_xml_path(str(WXAI.xml))
  cameras = json.loads(Path(CALIBRATION_FILE).read_text())["cameras"]
  for view, name in WXAI.cameras.items():
    np.testing.assert_allclose(model.camera(name).pos, cameras[view]["pos"], atol=1e-6)
    np.testing.assert_allclose(
      model.camera(name).quat, cameras[view]["quat"], atol=1e-5
    )


def test_measurement_recovers_the_object_pose() -> None:
  measurement = Measurement(ExternalView.load(), "push_t")
  pose = [0.35, 0.05, 0.8]
  image = np.full((720, 1280, 3), 150, np.uint8)
  image[measurement.render_object(pose) > 0] = (150, 40, 30)
  fit = measurement.object(image)
  assert fit.reliable
  np.testing.assert_allclose(fit.pose, pose, atol=2e-3)
  assert measurement.overlap(fit.pose, pose) > 0.97
