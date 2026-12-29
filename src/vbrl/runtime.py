from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import get_wandb_checkpoint_path

import vbrl.tasks  # noqa: F401
from vbrl.scenes.builder import replace_scene
from vbrl.training.runner import VbrlOnPolicyRunner


def default_device() -> str:
  return "cuda:0" if torch.cuda.is_available() else "cpu"


def play_env_cfg(
  task_id: str, *, num_envs: int, seed: int = 0, scene: str | None = None
) -> ManagerBasedRlEnvCfg:
  cfg = load_env_cfg(task_id, play=True)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  if scene is not None:
    replace_scene(cfg, scene)
  return cfg


def find_checkpoint(
  task_id: str,
  *,
  checkpoint_file: Path | None = None,
  wandb_run_path: str | None = None,
  wandb_checkpoint_name: str | None = None,
) -> Path:
  if (checkpoint_file is None) == (wandb_run_path is None):
    raise ValueError("Pass either a checkpoint file or a W&B run path.")
  if checkpoint_file is not None:
    return checkpoint_file
  directory = Path("logs/rsl_rl") / load_rl_cfg(task_id).experiment_name
  path, _ = get_wandb_checkpoint_path(
    directory.resolve(), Path(wandb_run_path), wandb_checkpoint_name
  )
  return path


def load_runner(
  env: RslRlVecEnvWrapper, task_id: str, checkpoint: Path, device: str
) -> VbrlOnPolicyRunner:
  runner = load_runner_cls(task_id)(env, asdict(load_rl_cfg(task_id)), device=device)
  policy = "student" if hasattr(runner.alg, "student") else "actor"
  runner.load(str(checkpoint), load_cfg={policy: True}, map_location=device)
  return runner


__all__ = ["default_device", "find_checkpoint", "load_runner", "play_env_cfg"]
