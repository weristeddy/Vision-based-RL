from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import vbrl.tasks
from vbrl.runtime import play_env_cfg
from vbrl.scenes.presets import SCENES, bank_images
from vbrl.tasks import vbrl_task_ids
from vbrl.tasks.push_chain.geometry import (
  ChainOverlap,
  LinkOverlap,
  chain_from_pose,
  reversed_links,
)
from vbrl.tasks.push_t.geometry import t_footprint
from vbrl.vision.registry import ARCHITECTURES

STUDENTS = {
  "LiftCube-WoodTable": (
    "DinoV2ViTS14-AfaFull6",
    "DinoV2ViTS14-Global",
    "R3MResNet50-AfaFull32",
    "R3MResNet50-Global",
    "NatureCnn-FlattenRelu",
    "CompactVit-Svea",
  ),
  "PushT-WoodTable": tuple(ARCHITECTURES),
  "PushChain3-WoodTable": (
    "DinoV2ViTS14-AfaFull6",
    "DinoV2ViTS14-Global",
    "R3MResNet50-AfaFull32",
    "R3MResNet50-Global",
    "NatureCnn-FlattenRelu",
    "CompactVit-Svea",
  ),
  "PushChain3-WoodTableImageGoal": tuple(
    name for name in ARCHITECTURES if name != "DinoV3ViTS16-Global"
  ),
}
TEACHERS = ("LiftCube", "PushT", "PushChain3", "PushChain4")
END_TO_END = (
  "LiftCube-WoodTableE2E",
  "PushT-WoodTableE2E",
  "PushChain3-WoodTableImageGoalE2E",
)
VISUAL_TASKS = (
  "Mjlab-LiftCube-WoodTable-NatureCnn-FlattenRelu-Trossen",
  "Mjlab-PushT-WoodTable-NatureCnn-FlattenRelu-Trossen",
  "Mjlab-PushChain3-WoodTableImageGoal-NatureCnn-FlattenRelu-Trossen",
)


def test_registered_task_ids() -> None:
  expected = {f"Mjlab-{task}-State-Trossen" for task in TEACHERS}
  expected |= {f"Mjlab-{task}-NatureCnn-FlattenRelu-Trossen" for task in END_TO_END}
  expected |= {
    f"Mjlab-{task}-{architecture}-Trossen"
    for task, architectures in STUDENTS.items()
    for architecture in architectures
  }
  assert set(vbrl_task_ids()) == expected
  assert len(expected) == 36


def test_students_match_their_id_and_do_not_observe_the_object() -> None:
  for task, architectures in STUDENTS.items():
    teacher = load_env_cfg(f"Mjlab-{task.split('-')[0]}-State-Trossen")
    for architecture in architectures:
      task_id = f"Mjlab-{task}-{architecture}-Trossen"
      env, agent = load_env_cfg(task_id), load_rl_cfg(task_id)
      assert agent.student.cnn_cfg == {"architecture": architecture}
      assert "obj_pose" not in env.observations["actor"].terms
      assert list(env.observations["teacher"].terms) == list(
        teacher.observations["actor"].terms
      )


def test_tasks_do_not_import_each_other() -> None:
  root = Path(vbrl.tasks.__file__).parent
  tasks = {path.name for path in root.iterdir() if (path / "config").is_dir()}
  assert tasks == {"lift_cube", "push_t", "push_chain"}
  for task in tasks:
    for path in (root / task).rglob("*.py"):
      for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
          assert not any(f"tasks.{other}" in node.module for other in tasks - {task})


def test_texture_banks() -> None:
  assert len(bank_images()) == 768
  assert len(bank_images(SCENES["real_texture_wood"].table.families)) == 153


def test_push_t_overlap() -> None:
  footprint = t_footprint()
  goal = torch.tensor([[0.35, 0.1, 0.4]])
  assert footprint.overlap(goal, goal).item() == 1.0
  assert footprint.overlap(goal + torch.tensor([[0.5, 0.0, 0.0]]), goal).item() == 0.0
  assert 0.5 < footprint.overlap(goal + torch.tensor([[0.0, 0.0, 0.2]]), goal) < 1.0


def test_chain_overlap_accepts_both_readings() -> None:
  chain = chain_from_pose(torch.tensor([[0.35, 0.0, 0.3, 0.5, -0.8]]))
  assert torch.all(LinkOverlap(3, "cpu")(chain, reversed_links(chain)) > 0.99)
  assert ChainOverlap(3, "cpu")(chain, reversed_links(chain)).item() > 0.99


@pytest.mark.sim
@pytest.mark.parametrize("task", TEACHERS)
def test_state_task_steps(task: str) -> None:
  cfg = play_env_cfg(f"Mjlab-{task}-State-Trossen", num_envs=2)
  env = ManagerBasedRlEnv(cfg, "cuda:0")
  env.reset()
  for _ in range(3):
    observations, reward, *_ = env.step(env.action_manager.action * 0.0 + 0.5)
  assert torch.isfinite(observations["actor"]).all()
  assert torch.isfinite(reward).all()
  env.close()


@pytest.mark.sim
@pytest.mark.parametrize(
  ("task_id", "scene"),
  [
    (VISUAL_TASKS[0], "real_table"),
    (VISUAL_TASKS[0], "object_color_sweep"),
    (VISUAL_TASKS[1], "marble019"),
    (VISUAL_TASKS[1], "ood_light"),
    (VISUAL_TASKS[2], "colour_swap"),
    (VISUAL_TASKS[2], "goal_color_sweep"),
  ],
)
def test_visual_task_steps_in_every_scene(task_id: str, scene: str) -> None:
  cfg = play_env_cfg(task_id, num_envs=2, scene=scene)
  env = ManagerBasedRlEnv(cfg, "cuda:0")
  env.reset()
  observations = env.step(env.action_manager.action * 0.0)[0]
  assert observations["camera"].shape == (2, 3, 224, 224)
  assert observations["camera"].float().std() > 0.0
  env.close()
