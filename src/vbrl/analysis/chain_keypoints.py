from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import REEVALUATION, TEACHERS, students, write_csv

PROJECT = "eduard-nicolae-robot-learning/mjlab"
TEACHER_ID = "Mjlab-PushChain3-State-Trossen"
FILE = "chain_keypoints.csv"


def task_id(encoder: str) -> str:
  return f"Mjlab-PushChain3-WoodTableImageGoal-{encoder}-Trossen"


def episodes(task: str, run: str) -> list[dict]:
  # As evaluation.checkpoints: the play config, 512 episodes, seed 0, the final
  # checkpoint; each episode's chain at its last step against its goal.
  import torch

  from vbrl.analysis.chain import keypoint_error
  from vbrl.evaluation.checkpoints import EPISODES, SEED
  from vbrl.evaluation.rollout import _reset_completed
  from vbrl.runtime import CheckpointRef, build_env, load_trained_policy

  env = build_env(task, device="cuda:0", num_envs=EPISODES, seed=SEED, auto_reset=False)
  env, _, policy, _ = load_trained_policy(
    env,
    task_id=task,
    device="cuda:0",
    ref=CheckpointRef(wandb_run_path=f"{PROJECT}/{run}"),
  )
  raw = env.unwrapped
  command = raw.command_manager.get_term(raw.command_manager.active_terms[0])
  env.seed(SEED)
  observations, _ = env.reset()
  recorded = torch.zeros(EPISODES, dtype=torch.bool, device=raw.device)
  error = torch.full((EPISODES,), float("nan"), device=raw.device)
  overlap = torch.full((EPISODES,), float("nan"), device=raw.device)
  for _ in range(raw.max_episode_length):
    with torch.inference_mode():
      actions = policy(observations)
    observations, _, dones, _ = env.step(actions)
    done = dones.bool()
    first = done & ~recorded
    if first.any():
      error[first] = keypoint_error(command.chain_links(), command.target_links)[first]
      overlap[first] = command.metrics["chain_overlap"][first]
      recorded |= first
    if bool(recorded.all()):
      break
    if done.any():
      observations = _reset_completed(env, done)
  env.close()
  return [
    {
      "episode": k,
      "keypoint_error_m": float(error[k]),
      "chain_overlap": float(overlap[k]),
    }
    for k in range(EPISODES)
  ]


def evaluate(force: bool) -> list[Path]:
  runs = [(run.id, task_id(encoder)) for run, encoder, _ in students("push_chain")]
  runs.append((TEACHERS["push_chain"], TEACHER_ID))
  written = []
  for run, task in runs:
    path = REEVALUATION / run / FILE
    if path.is_file() and not force:
      continue
    rows = episodes(task, run)
    written.append(write_csv(path, rows))
    values = np.array([r["keypoint_error_m"] for r in rows])
    print(f"{run} {task}: mean {1000 * np.nanmean(values):.1f} mm", flush=True)
  return written


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Chain Pushing: final mean keypoint distance of every student."
  )
  parser.add_argument("--force", action="store_true")
  for path in evaluate(parser.parse_args(argv).force):
    print(path)


if __name__ == "__main__":
  main()


__all__ = ["episodes", "evaluate"]
