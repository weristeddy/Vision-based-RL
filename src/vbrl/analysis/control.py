from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import (
  OUT,
  REAL_RESULTS,
  TEACHERS,
  deployed,
  read_csv,
  write_csv,
)
from vbrl.analysis.dataset import task_id
from vbrl.analysis.pairs import OBJECT, _cube_rest_height, env_for, load_policy
from vbrl.analysis.plot_style import RESULTS, TASKS

EPISODES = 32
CONTROL_HZ = 20
# Training episode length and real trial length (s); Cube Lifting trained on 20 s.
LENGTHS = {"lift_cube": (20.0,), "push_t": (10.0, 20.0), "push_chain": (15.0, 30.0)}
SUCCESS = {
  "lift_cube": "held_at_goal",
  "push_t": "final_success",
  "push_chain": "chain_final_success",
}
OUTCOME = {
  "lift_cube": "tcp_goal_error",
  "push_t": "overlap",
  "push_chain": "chain_overlap",
}


def teacher_id(task: str) -> str:
  return f"Mjlab-{TASKS[task].wandb}-State-Trossen"


def _lift_start(folder: Path, trial: str, offsets: dict) -> tuple[Any, bool]:
  from vbrl.rig.measure import measure_object, read, view_for

  image = read(folder / "start_external.png")
  fit = measure_object(view_for(image), image, "lift_cube")
  pose = np.array(fit.pose[:3], dtype=float)
  pose[:2] += offsets.get(trial, (0.0, 0.0))
  return pose, fit.reliable


def configurations(task: str) -> list[dict]:
  # One per real trial: the object fitted at its start, the trial's goal.
  root = REAL_RESULTS / task
  offsets = {}
  if task == "lift_cube":
    for r in read_csv(RESULTS / "features" / "pairs_lift_cube.csv"):
      offsets.setdefault(
        r["trial"],
        (float(r["cube_fit_dx_mm"]) / 1000, float(r["cube_fit_dy_mm"]) / 1000),
      )
  out = []
  for row in read_csv(root / "results.csv"):
    trial = f"goal{row['goal']}/{row['encoder']}/run{row['run']}"
    folder = root / trial
    episode = json.loads((folder / "episode.json").read_text())
    if task == "lift_cube":
      start, reliable = _lift_start(folder, trial, offsets)
    else:
      start, reliable = (
        json.loads(row["start_pose"]),
        row["start_fit_reliable"] == "True",
      )
    if reliable:
      out.append(
        {
          "trial": trial,
          "variant": row["encoder"],
          "goal": int(row["goal"]),
          "start": int(row["run"]),
          "object": np.asarray(start, dtype=float),
          "target": np.asarray(episode["goal"], dtype=float),
        }
      )
  return out


def _start_at(
  env: Any, task: str, configs: list[dict], episodes: int = EPISODES
) -> None:
  # Every reset puts env i's object and goal at configuration i // episodes.
  import torch

  from vbrl.analysis.pairs import _set_chain, _set_t, _yaw_quat

  command = env.command_manager.get_term(env.command_manager.active_terms[0])
  original = command._resample_command
  device = env.device
  objects = torch.tensor(
    np.repeat([c["object"] for c in configs], episodes, 0),
    dtype=torch.float32,
    device=device,
  )
  goals = torch.tensor(
    np.repeat([c["target"] for c in configs], episodes, 0),
    dtype=torch.float32,
    device=device,
  )

  def resample(env_ids: Any) -> None:
    original(env_ids)
    origins = env.scene.env_origins[env_ids]
    start, goal = objects[env_ids], goals[env_ids]
    if task == "push_chain":
      # A few fitted starts fold past the simulator's hinge limit (95 deg).
      limit = command.cfg.hinge_range
      start = torch.cat((start[:, :3], start[:, 3:].clamp(-limit, limit)), -1)
      _set_chain(command, env_ids, start, goal, origins, False)
    elif task == "push_t":
      _set_t(command, env_ids, start, goal, origins, False)
    else:
      cube = env.scene[OBJECT[task]]
      height = torch.full_like(start[:, :1], _cube_rest_height())
      pose = torch.cat(
        (origins + torch.cat((start[:, :2], height), -1), _yaw_quat(start[:, 2])), -1
      )
      cube.write_root_link_pose_to_sim(pose, env_ids=env_ids)
      cube.write_root_link_velocity_to_sim(
        torch.zeros_like(pose[:, :6]), env_ids=env_ids
      )
      command.target_pos[env_ids] = origins + goal[:, :3]

  command._resample_command = resample


def episodes(
  task: str,
  policy_task: str,
  run: str,
  configs: list[dict],
  repeats: int = EPISODES,
  modify: Any = None,
) -> list[dict]:
  import torch

  from vbrl.evaluation.rollout import _reset_completed

  lengths = LENGTHS[task]
  count = len(configs) * repeats
  env = env_for(policy_task, count, max(lengths), modify=modify)
  _start_at(env, task, configs, repeats)
  env, _, policy, _ = load_policy(env, policy_task, run)
  raw = env.unwrapped
  command = raw.command_manager.get_term(raw.command_manager.active_terms[0])
  env.seed(0)
  observations, _ = env.reset()
  alive = torch.ones(count, dtype=torch.bool, device=raw.device)
  final = torch.zeros(count, device=raw.device)
  best = torch.full((count,), -float("inf"), device=raw.device)
  success = torch.zeros(count, device=raw.device)
  marks = {round(length * CONTROL_HZ): length for length in lengths}
  rows = []
  for step in range(1, max(marks) + 1):
    with torch.inference_mode():
      observations, _, dones, _ = env.step(policy(observations))
    value = command.metrics[OUTCOME[task]]
    final = torch.where(alive, value, final)
    best = torch.where(alive, torch.maximum(best, value), best)
    success = torch.where(alive, command.metrics[SUCCESS[task]], success)
    alive &= ~dones.bool()
    if bool(dones.any()):
      # An ended episode keeps its last values; the env only needs a reset to step.
      with torch.inference_mode():
        observations = _reset_completed(env, dones.bool())
    if step in marks:
      values = {
        "success": success.cpu().numpy(),
        "final": final.cpu().numpy(),
        "best": best.cpu().numpy(),
      }
      for k in range(count):
        config = configs[k // repeats]
        row = {
          "trial": config["trial"],
          "goal": config["goal"],
          "start": config["start"],
          "episode": k % repeats,
          "length_s": marks[step],
          "success": float(values["success"][k]),
        }
        if task == "lift_cube":
          row["final_distance_m"] = float(values["final"][k])
        else:
          row["final_overlap"] = float(values["final"][k])
          row["max_overlap"] = float(values["best"][k])
        rows.append(row)
  env.close()
  return rows


def run(
  task: str, force: bool, variants: list[str] | None = None, suffix: str = ""
) -> Path:
  path = OUT / f"control_{task}{suffix}.csv"
  if path.is_file() and not force:
    return path
  configs = configurations(task)
  policies = [
    (
      variant,
      run_id,
      task_id(task, variant),
      [c for c in configs if c["variant"] == variant],
    )
    for variant, run_id in deployed(task).items()
    if variants is None or variant in variants
  ]
  policies.append(("Teacher", TEACHERS[task], teacher_id(task), configs))
  rows = []
  for variant, run_id, policy_task, mine in policies:
    for row in episodes(task, policy_task, run_id, mine):
      rows.append({"task": task, "policy": variant, "run": run_id, **row})
    print(f"{task} {variant}: {len(mine)} configurations", flush=True)
  return write_csv(path, rows)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Simulated episodes from the real trials' starts and goals."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  parser.add_argument("--variant", action="append", help="default: every deployed")
  parser.add_argument("--output-suffix", default="", help="e.g. _priority")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    print(run(task, args.force, args.variant, args.output_suffix))


if __name__ == "__main__":
  main()


__all__ = ["configurations", "episodes", "run"]
