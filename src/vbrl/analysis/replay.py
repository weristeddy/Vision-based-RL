from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis.behavior import OUT, REAL_RESULTS
from vbrl.analysis.control import LENGTHS, _start_at, configurations, teacher_id
from vbrl.analysis.feature_analysis import _read, _write
from vbrl.analysis.pairs import States, env_for, read_states, set_states, sim_joints
from vbrl.analysis.real_fits import POSE
from vbrl.analysis.real_fits import path as fits_path

TASKS = ("push_t", "push_chain")
EVERY = 5


def _targets(configs: list[dict], steps: int) -> Any:
  # Each trial's commanded arm targets, the last held when it stopped early.
  out = []
  for c in configs:
    target = np.load(REAL_RESULTS / c["task"] / c["trial"] / "trace.npz")["target"]
    out.append(np.concatenate([target, np.repeat(target[-1:], steps - len(target), 0)]))
  return np.stack(out)[:, :steps]


def _first_joints(configs: list[dict]) -> Any:
  return np.stack(
    [
      sim_joints(
        np.load(REAL_RESULTS / c["task"] / c["trial"] / "trace.npz")["joint_pos"][:1]
      )[0]
      for c in configs
    ]
  )


def simulate(
  task: str, configs: list[dict], tilted: bool
) -> dict[tuple[str, int], Any]:
  # The real trials' commands, open loop, through the simulated controller (delay,
  # ramp, gains), from each trial's fitted start and the arm's recorded first pose;
  # on the flat training table or on the rig's calibrated plane (the twins').
  import torch

  steps = round(max(LENGTHS[task]) * 20)
  env = env_for(teacher_id(task), len(configs), max(LENGTHS[task]))
  _start_at(env, task, configs, 1)
  env.reset()
  device = env.device
  robot = env.scene["robot"]
  first = _first_joints(configs)
  if tilted:
    objects = np.array([c["object"] for c in configs])
    goals = np.array([c["target"] for c in configs])
    set_states(env, task, States(first, objects, goals), rig=True)
  joints = torch.tensor(first, dtype=torch.float32, device=device)
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
  term = env.action_manager.get_term(env.action_manager.active_terms[0])
  term.reset(torch.arange(len(configs), device=device))
  targets = torch.tensor(_targets(configs, steps), dtype=torch.float32, device=device)
  alive = torch.ones(len(configs), dtype=torch.bool, device=device)
  poses = {}
  with torch.inference_mode():
    for step in range(steps):
      width = term.target.shape[1]
      actions = ((targets[:, step, :width] - term.target) / term._scale).clamp(-1, 1)
      _, _, terminated, truncated, _ = env.step(actions)
      done = (terminated | truncated).bool()
      alive &= ~done
      if bool(done.any()):
        # An ended trial stays out of the record; the env only needs a reset.
        env.reset(env_ids=done.nonzero()[:, 0])
      if (step + 1) % EVERY == 0 or step == 0:
        states = read_states(env, task)
        for k in np.flatnonzero(alive.cpu().numpy()):
          poses[(configs[k]["trial"], step + 1 if step else 0)] = states.objects[k]
  env.close()
  return poses


def errors(task: str, sim: Any, real: Any) -> dict[str, float]:
  out = {"position_error_mm": 1000 * float(np.hypot(*(sim[:2] - real[:2])))}
  if task == "push_chain":
    from vbrl.analysis.chain import pose_keypoint_error

    out["keypoint_error_mm"] = 1000 * pose_keypoint_error(sim, real)
  else:
    out["yaw_error_deg"] = float(
      np.degrees(abs(np.angle(np.exp(1j * (sim[2] - real[2])))))
    )
  return out


def rows(task: str) -> list[dict]:
  from vbrl.rig.measure import overlap

  configs = [{**c, "task": task} for c in configurations(task)]
  goals = {c["trial"]: c["target"] for c in configs}
  fits = [r for r in _read(fits_path(task)) if r["reliable"] == "True"]
  out = []
  for geometry, tilted in (("flat", False), ("tilted", True)):
    poses = simulate(task, configs, tilted)
    for r in fits:
      key = (r["trial"], int(r["step"]))
      if key not in poses:
        continue
      real = np.array([float(r[c]) for c in POSE[task]])
      sim = np.asarray(poses[key], dtype=float)
      out.append(
        {
          "task": task,
          "geometry": geometry,
          "variant": r["trial"].split("/")[1],
          "trial": r["trial"],
          "step": key[1],
          **{f"sim_{c}": float(v) for c, v in zip(POSE[task], sim, strict=True)},
          **{f"real_{c}": float(v) for c, v in zip(POSE[task], real, strict=True)},
          **errors(task, sim, real),
          "sim_overlap": overlap(task, sim, goals[r["trial"]]),
          "real_overlap": float(r["overlap"]),
        }
      )
  return out


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="The real trials' arm commands replayed in simulation."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    print(_write(OUT / f"replay_{task}.csv.gz", rows(task)))


if __name__ == "__main__":
  main()


__all__ = ["rows", "simulate"]
