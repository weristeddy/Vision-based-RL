from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
from mjlab.rl import RslRlPpoAlgorithmCfg
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from vbrl.vision.model import cache_features

MIN_LEARNING_RATE = 1.0e-5
MAX_LEARNING_RATE = 1.0e-2


@dataclass
class VisualPpoCfg(RslRlPpoAlgorithmCfg):
  gradient_accumulation_steps: int = 1
  early_stop_kl: bool = False
  bound_loss_coef: float = 0.0
  action_head_init_scale: float = 1.0
  class_name: str = "vbrl.training.ppo:VisualPPO"


class VisualPPO(PPO):
  def __init__(
    self,
    *args,
    gradient_accumulation_steps: int = 1,
    early_stop_kl: bool = False,
    bound_loss_coef: float = 0.0,
    action_head_init_scale: float = 1.0,
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.gradient_accumulation_steps = gradient_accumulation_steps
    self.early_stop_kl = early_stop_kl
    self.bound_loss_coef = bound_loss_coef
    with torch.no_grad():
      self.actor.mlp[-1].weight.mul_(action_head_init_scale)
      self.actor.mlp[-1].bias.zero_()

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> VisualPPO:
    steps, cfg["num_steps_per_env"] = cfg["num_steps_per_env"], 0
    algorithm = PPO.construct_algorithm(obs, env, cfg, device)
    cfg["num_steps_per_env"] = steps
    stored = cache_features(algorithm._raw_actor, obs.to(device))
    algorithm.storage = RolloutStorage(
      "rl", env.num_envs, steps, stored, [env.num_actions], device
    )
    return algorithm

  def act(self, obs: TensorDict) -> torch.Tensor:
    return super().act(cache_features(self._raw_actor, obs))

  def update(self) -> dict[str, float]:
    updates: list[dict[str, float]] = []
    checks: list[dict[str, float]] = []
    stopped = False
    for batch in self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    ):
      if self.normalize_advantage_per_mini_batch:
        advantages = batch.advantages
        batch.advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

      self.optimizer.zero_grad()
      losses, divergence = self._backward(batch)
      checks.append(divergence)
      if self.early_stop_kl and updates and divergence["approx_kl"] > self.desired_kl:
        self.optimizer.zero_grad()
        stopped = True
        break
      if self.schedule == "adaptive":
        self._adapt_learning_rate(divergence["kl"])

      if self.is_multi_gpu:
        self.reduce_parameters()
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()
      updates.append(losses)

    self.storage.clear()
    return {
      **_mean(updates),
      **_mean(checks),
      "performed_updates": float(len(updates)),
      "kl_stopped_early": float(stopped),
    }

  def _backward(
    self, batch: RolloutStorage.Batch
  ) -> tuple[dict[str, float], dict[str, float]]:
    steps = self.gradient_accumulation_steps
    size, remainder = divmod(len(batch.actions), steps)
    if remainder:
      raise ValueError(f"{len(batch.actions)} samples do not split into {steps} steps.")
    losses, divergences = [], []
    for start in range(0, steps * size, size):
      loss, terms, divergence = self._loss(batch, slice(start, start + size))
      (loss / steps).backward()
      losses.append(terms)
      divergences.append(divergence)
    divergence = torch.stack(divergences).mean(dim=0)
    if self.is_multi_gpu:
      torch.distributed.all_reduce(divergence)
      divergence /= self.gpu_world_size
    loss_names = ("value", "surrogate", "entropy", "mean_action_saturation")
    return (
      dict(zip(loss_names, torch.stack(losses).mean(dim=0).tolist(), strict=True)),
      dict(zip(("kl", "approx_kl", "clip_fraction"), divergence.tolist(), strict=True)),
    )

  def _loss(
    self, batch: RolloutStorage.Batch, rows: slice
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observations = batch.observations[rows]
    self.actor(observations, stochastic_output=True)
    values = self.critic(observations)
    log_ratio = (
      self.actor.get_output_log_prob(batch.actions[rows])
      - batch.old_actions_log_prob[rows].squeeze()
    )
    ratio = log_ratio.exp()

    advantages = batch.advantages[rows].squeeze()
    clipped_ratio = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
    surrogate = torch.max(-advantages * ratio, -advantages * clipped_ratio).mean()

    returns = batch.returns[rows]
    value_error = (values - returns).square()
    if self.use_clipped_value_loss:
      old_values = batch.values[rows]
      change = (values - old_values).clamp(-self.clip_param, self.clip_param)
      value_error = torch.max(value_error, (old_values + change - returns).square())
    value = value_error.mean()

    entropy = self.actor.output_entropy.mean()
    excess = (self.actor.output_mean.abs() - 1.0).clamp(min=0.0)
    loss = (
      surrogate
      + self.value_loss_coef * value
      - self.entropy_coef * entropy
      + self.bound_loss_coef * excess.square().sum(dim=-1).mean()
    )
    with torch.no_grad():
      saturation = (excess > 0.0).float().mean()
      kl = self.actor.get_kl_divergence(
        tuple(parameter[rows] for parameter in batch.old_distribution_params),
        self.actor.output_distribution_params,
      )
      outside_clip = (ratio - 1.0).abs() > self.clip_param
      approx_kl = (ratio - 1.0 - log_ratio).mean()
      divergence = torch.stack((kl.mean(), approx_kl, outside_clip.float().mean()))
    return (
      loss,
      torch.stack((value, surrogate, entropy, saturation)).detach(),
      divergence,
    )

  def _adapt_learning_rate(self, kl: float) -> None:
    if kl > 2.0 * self.desired_kl:
      self.learning_rate = max(MIN_LEARNING_RATE, self.learning_rate / 1.5)
    elif 0.0 < kl < self.desired_kl / 2.0:
      self.learning_rate = min(MAX_LEARNING_RATE, self.learning_rate * 1.5)
    for group in self.optimizer.param_groups:
      group["lr"] = self.learning_rate


def _mean(rows: list[Mapping[str, float]]) -> dict[str, float]:
  return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


__all__ = ["VisualPPO", "VisualPpoCfg"]
