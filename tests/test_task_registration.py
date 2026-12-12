from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mjlab")


EXPECTED_TASK_IDS = frozenset(
  (
    "Mjlab-LiftCube-State-Trossen",
    "Mjlab-LiftCube-WoodTable-DinoV2ViTS14-AfaFull6-Trossen",
    "Mjlab-LiftCube-WoodTable-DinoV2ViTS14-Global-Trossen",
    "Mjlab-LiftCube-WoodTable-R3MResNet50-AfaFull32-Trossen",
    "Mjlab-LiftCube-WoodTable-R3MResNet50-Global-Trossen",
    "Mjlab-LiftCube-WoodTable-NatureCnn-FlattenRelu-Trossen",
    "Mjlab-LiftCube-WoodTable-CompactVit-Svea-Trossen",
    "Mjlab-PushT-State-Trossen",
    "Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen",
    "Mjlab-PushT-WoodTable-DinoV2ViTS14-Global-Trossen",
    "Mjlab-PushT-WoodTable-DinoV3ViTS16-AfaFull6-Trossen",
    "Mjlab-PushT-WoodTable-R3MResNet50L3-AfaFull16-Trossen",
    "Mjlab-PushT-WoodTable-DinoV3ViTS16-Global-Trossen",
    "Mjlab-PushT-WoodTable-R3MResNet50-AfaFull32-Trossen",
    "Mjlab-PushT-WoodTable-R3MResNet50-Global-Trossen",
    "Mjlab-PushT-WoodTable-NatureCnn-FlattenRelu-Trossen",
    "Mjlab-PushT-WoodTable-CompactVit-Svea-Trossen",
    "Mjlab-PushChain3-State-Trossen",
    "Mjlab-PushChain4-State-Trossen",
    "Mjlab-PushChain3-WoodTable-DinoV2ViTS14-AfaFull6-Trossen",
    "Mjlab-PushChain3-WoodTable-DinoV2ViTS14-Global-Trossen",
    "Mjlab-PushChain3-WoodTable-R3MResNet50-AfaFull32-Trossen",
    "Mjlab-PushChain3-WoodTable-R3MResNet50-Global-Trossen",
    "Mjlab-PushChain3-WoodTable-NatureCnn-FlattenRelu-Trossen",
    "Mjlab-PushChain3-WoodTable-CompactVit-Svea-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-AfaFull6-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-DinoV3ViTS16-AfaFull6-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-Global-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-AfaFull32-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-Global-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50L3-AfaFull16-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-NatureCnn-FlattenRelu-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoal-CompactVit-Svea-Trossen",
    "Mjlab-LiftCube-WoodTableE2E-NatureCnn-FlattenRelu-Trossen",
    "Mjlab-PushT-WoodTableE2E-NatureCnn-FlattenRelu-Trossen",
    "Mjlab-PushChain3-WoodTableImageGoalE2E-NatureCnn-FlattenRelu-Trossen",
  )
)


def test_the_registered_id_set_is_exactly_these_tasks() -> None:
  from vbrl.tasks import vbrl_task_ids

  assert frozenset(vbrl_task_ids()) == EXPECTED_TASK_IDS
  assert len(EXPECTED_TASK_IDS) == 36


def test_no_id_names_the_default_camera() -> None:
  from vbrl.tasks import vbrl_task_ids

  assert not [t for t in vbrl_task_ids() if "VisualCam" in t]


def test_rl_def_asserts_task_ids_that_actually_exist() -> None:
  import re

  from vbrl.tasks import vbrl_task_ids

  definition = Path(__file__).resolve().parent.parent / "rl.def"
  test_block = definition.read_text().split("%test", 1)[1]
  asserted = set(re.findall(r'"(Mjlab-[A-Za-z0-9-]+)"', test_block))

  assert asserted, "rl.def's %test names no task IDs at all"
  missing = sorted(asserted - set(vbrl_task_ids()))
  assert not missing, f"rl.def's %test requires unregistered task IDs: {missing}"


def test_every_visual_task_sees_the_one_external_camera() -> None:
  from mjlab.tasks.registry import load_env_cfg

  from vbrl.tasks import vbrl_task_ids

  retired = {"external_front_cam", "external_tilted_cam"}
  seen_external = 0
  for task_id in vbrl_task_ids():
    sensors = {s.name for s in (load_env_cfg(task_id).scene.sensors or ())}
    assert not (sensors & retired), f"{task_id} names a retired camera"
    external = {s for s in sensors if s.startswith("external")}
    assert external <= {"external_cam"}, f"{task_id} has {external}"
    seen_external += bool(external)

  assert seen_external == 25


def test_every_push_t_arm_samples_the_full_goal_yaw() -> None:
  from mjlab.tasks.registry import load_env_cfg

  from vbrl.tasks import vbrl_task_ids

  for task_id in vbrl_task_ids():
    if not task_id.startswith("Mjlab-PushT-"):
      continue
    cfg = load_env_cfg(task_id)
    command = cfg.commands["push_t_goal"]
    assert cfg.curriculum == {}, task_id
    assert command.success_threshold == pytest.approx(0.90), task_id
    assert command.target_yaw_range == pytest.approx((-math.pi, math.pi)), task_id


def test_a_play_environment_never_carries_a_curriculum() -> None:
  from mjlab.tasks.registry import load_env_cfg

  from vbrl.tasks import vbrl_task_ids

  for task_id in vbrl_task_ids():
    assert load_env_cfg(task_id, play=True).curriculum == {}, task_id


def test_every_visual_id_names_a_row_of_the_architecture_table() -> None:
  import re

  from vbrl.tasks import vbrl_task_ids
  from vbrl.vision.architectures import ARCHITECTURES

  registered = vbrl_task_ids()
  for task_id in registered:
    if task_id.endswith("-State-Trossen"):
      continue
    token = re.sub(r"^Mjlab-\w+-\w+-|-\w+$", "", task_id)
    assert token in ARCHITECTURES, task_id


def test_registration_is_task_local_and_static() -> None:
  root = Path("src/vbrl/tasks")
  for package in (
    root / "lift_cube/config/trossen_realistic",
    root / "push_t/config/trossen_realistic",
    root / "push_chain/config/trossen_realistic",
  ):
    assert (package / "__init__.py").is_file()
    assert (package / "env_cfgs.py").is_file()
    assert (package / "rl_cfg.py").is_file()


def test_installed_entry_points_include_tasks_and_console_commands() -> None:
  pyproject = Path("pyproject.toml").read_text(encoding="utf-8")

  assert '[project.entry-points."mjlab.tasks"]' in pyproject
  assert 'vbrl = "vbrl.tasks"' in pyproject
  for command, target in {
    "vbrl-list": "vbrl.scripts.list_registries:main",
    "vbrl-train": "vbrl.scripts.train:main",
    "vbrl-evaluate": "vbrl.scripts.evaluate:main",
    "vbrl-play": "vbrl.scripts.play:main",
    "vbrl-fetch-backbones": "vbrl.scripts.fetch_backbones:main",
    "vbrl-measure": "vbrl.rig.measure:main",
  }.items():
    assert f'{command} = "{target}"' in pyproject


def test_task_packages_populate_registry_in_a_fresh_process() -> None:
  source = """
import json
from vbrl.tasks import vbrl_task_ids
print(json.dumps(list(vbrl_task_ids())))
"""
  environment = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
  result = subprocess.run(
    [sys.executable, "-c", source],
    check=True,
    capture_output=True,
    text=True,
    env=environment,
  )

  registered = json.loads(result.stdout.strip().splitlines()[-1])
  assert frozenset(registered) == EXPECTED_TASK_IDS


def test_native_registry_returns_independent_environment_and_agent_copies() -> None:
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  task_id = "Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen"
  first_env, second_env = load_env_cfg(task_id), load_env_cfg(task_id)
  first_agent, second_agent = load_rl_cfg(task_id), load_rl_cfg(task_id)

  assert first_env is not second_env
  assert first_env is not load_env_cfg(task_id, play=True)
  assert first_agent is not second_agent

  original_envs = second_env.scene.num_envs
  original_iterations = second_agent.max_iterations
  first_env.scene.num_envs = 7
  first_agent.max_iterations = 9
  assert second_env.scene.num_envs == original_envs
  assert second_agent.max_iterations == original_iterations


def test_every_registered_train_config_is_cloudpickle_serializable() -> None:
  import cloudpickle

  from vbrl.scripts.train import TrainConfig

  for task_id in sorted(EXPECTED_TASK_IDS):
    train_cfg = TrainConfig.from_task(task_id)
    restored = cloudpickle.loads(cloudpickle.dumps(train_cfg))
    assert restored.agent.wandb_tags == train_cfg.agent.wandb_tags
    assert restored.env.scene.num_envs == train_cfg.env.scene.num_envs


def test_push_t_rgb_camera_pose_is_drawn_once_per_env() -> None:
  from vbrl.tasks.push_t.config.trossen_realistic.env_cfgs import (
    trossen_realistic_push_t_rgb_env_cfg,
  )

  cfg = trossen_realistic_push_t_rgb_env_cfg(scene="real_table")
  for name in ("camera_position", "camera_orientation", "camera_fovy"):
    assert cfg.events[name].mode == "startup", name


def test_push_t_rgb_critic_sees_clean_goal_and_relative_pose() -> None:
  from vbrl.tasks.push_t.config.trossen_realistic.env_cfgs import (
    trossen_realistic_push_t_rgb_env_cfg,
  )

  cfg = trossen_realistic_push_t_rgb_env_cfg(scene="real_table")
  actor = cfg.observations["actor"].terms
  critic = cfg.observations["critic"].terms
  assert actor["target_pose"].params.get("calibration_bias", True)
  assert critic["target_pose"].params["calibration_bias"] is False
  assert {"relative_yaw", "object_to_goal", "ee_to_object"} <= set(critic)
  assert not {"relative_yaw", "object_to_goal", "ee_to_object"} & set(actor)
