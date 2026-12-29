from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import wandb
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

from vbrl.runtime import load_runner, play_env_cfg
from vbrl.scenes.presets import (
  COLOUR_SWEEP_SCENES,
  SWEEP_COLOURS,
  sweep_index,
  sweep_rgb,
)

from .rollout import run_episodes

EPISODES = 512
SEED = 0

Row = dict[str, Any]


def iteration(checkpoint: Path) -> int:
  return int(checkpoint.stem.removeprefix("model_"))


def saved_checkpoints(directory: Path) -> list[Path]:
  return sorted(directory.glob("model_*.pt"), key=iteration)


def evaluate(
  task_id: str, checkpoints: Sequence[Path], *, device: str, scene: str | None = None
) -> list[dict[str, torch.Tensor]]:
  cfg = play_env_cfg(task_id, num_envs=EPISODES, seed=SEED, scene=scene)
  cfg.auto_reset = False
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg, device), clip_actions=load_rl_cfg(task_id).clip_actions
  )
  results = []
  for checkpoint in checkpoints:
    policy = load_runner(env, task_id, checkpoint, device).get_inference_policy(device)
    results.append(run_episodes(env, policy, seed=SEED))
  env.close()
  return results


def evaluate_curve(
  task_id: str, checkpoints: Sequence[Path], *, device: str
) -> list[Row]:
  results = evaluate(task_id, checkpoints, device=device)
  return [
    {"iteration": iteration(checkpoint), **_means(episodes)}
    for checkpoint, episodes in zip(checkpoints, results, strict=True)
  ]


def evaluate_scenes(
  task_id: str, checkpoint: Path, scenes: Iterable[str], *, device: str
) -> tuple[list[Row], list[Row]]:
  rows, colours = [], []
  for scene in scenes:
    (episodes,) = evaluate(task_id, [checkpoint], device=device, scene=scene)
    rows.append({"scene": scene, **_means(episodes)})
    if scene in COLOUR_SWEEP_SCENES:
      colours += _by_colour(scene, episodes)
  return rows, colours


def _means(episodes: dict[str, torch.Tensor]) -> dict[str, float]:
  return {name: values.mean().item() for name, values in episodes.items()}


def _by_colour(scene: str, episodes: dict[str, torch.Tensor]) -> list[Row]:
  colour = torch.tensor([sweep_index(i, EPISODES) for i in range(EPISODES)])
  rows = []
  for index in range(SWEEP_COLOURS):
    red, green, blue = sweep_rgb(index)
    shown = {name: values.cpu()[colour == index] for name, values in episodes.items()}
    position = {"scene": scene, "colour": index, "r": red, "g": green, "b": blue}
    rows.append({**position, **_means(shown)})
  return rows


def write_results(
  directory: Path, curve: list[Row], scenes: list[Row], colours: list[Row]
) -> None:
  directory.mkdir(parents=True, exist_ok=True)
  for name, rows in (
    ("evaluation", curve),
    ("final_evaluation", scenes),
    ("final_colour_sweeps", colours),
  ):
    if rows:
      with (directory / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _table(rows: list[Row]) -> wandb.Table:
  return wandb.Table(columns=list(rows[0]), data=[list(row.values()) for row in rows])


def log_results(
  run: wandb.Run, curve: list[Row], scenes: list[Row], colours: list[Row]
) -> None:
  run.define_metric("eval/iteration")
  run.define_metric("eval/*", step_metric="eval/iteration")
  for row in curve:
    run.log({f"eval/{name}": value for name, value in row.items()})
  if scenes:
    table = _table(scenes)
    chart = wandb.plot.bar(table, "scene", "success", title="success")
    run.log({"final/scenes": table, "final/success": chart})
  for row in scenes:
    scene = row["scene"]
    run.summary.update(
      {f"final/{scene}/{k}": v for k, v in row.items() if k != "scene"}
    )
  if colours:
    run.log({"final/colour_sweeps": _table(colours)})


__all__ = [
  "evaluate_curve",
  "evaluate_scenes",
  "log_results",
  "saved_checkpoints",
  "write_results",
]
