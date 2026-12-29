from __future__ import annotations

from typing import Any

import torch
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict


def _outcome(env: RslRlVecEnvWrapper, timed_out: torch.Tensor) -> dict[str, Any]:
  commands = env.unwrapped.command_manager
  metrics = dict(commands.get_term(commands.active_terms[0]).metrics)
  return {
    "success": metrics.pop("episode_success"),
    "timed_out": timed_out,
    "terminated": ~timed_out,
    **metrics,
  }


def run_episodes(
  env: RslRlVecEnvWrapper, policy: Any, *, seed: int
) -> dict[str, torch.Tensor]:
  env.seed(seed)
  observations, _ = env.reset()
  running = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  results = {
    name: torch.zeros(env.num_envs, device=env.device) for name in ("reward", "length")
  }
  while running.any():
    with torch.inference_mode():
      actions = policy(observations)
    observations, reward, done, extras = env.step(actions)
    results["reward"] += reward * running
    results["length"] += running
    done = done.bool()
    finished = done & running
    for name, value in _outcome(env, extras["time_outs"].bool()).items():
      kept = results.setdefault(name, torch.zeros(env.num_envs, device=env.device))
      results[name] = torch.where(finished, value.float(), kept)
    running &= ~done
    if done.any():
      env_ids = done.nonzero().flatten()
      observations, _ = env.unwrapped.reset(env_ids=env_ids)
      observations = TensorDict(observations, batch_size=[env.num_envs])
  return results


__all__ = ["run_episodes"]
