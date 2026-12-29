from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_rl_cfg
from tensordict import TensorDict

import vbrl.tasks  # noqa: F401
from vbrl.evaluation.checkpoints import saved_checkpoints
from vbrl.scripts.train import TrainConfig, finish, launch
from vbrl.training.ppo import VisualPPO

TEACHER = "Mjlab-LiftCube-State-Trossen"
STUDENT = "Mjlab-LiftCube-WoodTable-NatureCnn-FlattenRelu-Trossen"


def update(accumulation: int) -> dict[str, torch.Tensor]:
  torch.manual_seed(0)
  cfg = dataclasses.asdict(load_rl_cfg(TEACHER))
  cfg |= {"multi_gpu": None, "num_steps_per_env": 4}
  cfg["algorithm"]["gradient_accumulation_steps"] = accumulation
  for name in ("actor", "critic"):
    cfg[name] = {k: v for k, v in cfg[name].items() if v and not k.startswith("rnn")}
  env = SimpleNamespace(num_envs=32, num_actions=7)

  def observe() -> TensorDict:
    return TensorDict({"actor": torch.randn(32, 9), "critic": torch.randn(32, 9)}, 32)

  algorithm = VisualPPO.construct_algorithm(observe(), env, cfg, "cpu")
  with torch.inference_mode():
    for _ in range(4):
      actions = algorithm.act(observe())
      reward = -actions.square().sum(-1)
      algorithm.process_env_step(observe(), reward, torch.zeros(32), {})
    algorithm.compute_returns(observe())
  algorithm.update()
  return algorithm.actor.state_dict()


def test_gradient_accumulation_does_not_change_the_update() -> None:
  whole, accumulated = update(1), update(4)
  for name, value in whole.items():
    torch.testing.assert_close(accumulated[name], value)


def train(task_id: str, folder: Path, load: Path | None = None) -> Path:
  cfg = TrainConfig.from_task(task_id)
  cfg.env.scene.num_envs = 8
  cfg.agent.max_iterations = 2
  cfg.agent.logger = "tensorboard"
  cfg.agent.experiment_name = "test"
  if load:
    cfg.agent.resume = True
    cfg.agent.load_run = load.name
  log_dir = folder / "test" / task_id
  launch(task_id, dataclasses.replace(cfg, log_root=str(folder)), log_dir)
  return log_dir


@pytest.mark.sim
def test_teacher_distills_into_a_student(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr("vbrl.evaluation.checkpoints.EPISODES", 4)
  teacher = train(TEACHER, tmp_path)
  assert saved_checkpoints(teacher)
  student = train(STUDENT, tmp_path, load=teacher)
  assert (student / f"{student.name}.onnx").is_file()

  cfg = TrainConfig.from_task(STUDENT)
  cfg.agent.logger = "tensorboard"
  cfg.agent.evaluation_scenes = ("marble019",)
  finish(STUDENT, cfg, student, upload=False)
  for name in ("evaluation", "final_evaluation"):
    assert (student / f"{name}.csv").is_file()
  assert len(saved_checkpoints(student)) == 1
