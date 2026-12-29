from __future__ import annotations

from typing import Any

from mjlab.rl import RslRlModelCfg

from vbrl.scenes.presets import EVALUATION_SCENES
from vbrl.training.distillation import DistillationRunnerCfg
from vbrl.training.ppo import VisualPpoCfg
from vbrl.training.runner import VbrlOnPolicyRunnerCfg

WANDB_TAG_MAX_LENGTH = 64
TEACHER_INIT_STD = 1.0
STUDENT_INIT_STD = 0.1
MAX_STD = 1.5


def pushing_ppo_cfg() -> VisualPpoCfg:
  return VisualPpoCfg(
    num_learning_epochs=4,
    num_mini_batches=16,
    learning_rate=1.0e-4,
    schedule="fixed",
    gamma=0.99625,
    lam=0.9,
    entropy_coef=0.005,
    desired_kl=0.1,
    early_stop_kl=True,
    max_grad_norm=0.5,
    value_loss_coef=0.5,
    use_clipped_value_loss=False,
    normalize_advantage_per_mini_batch=True,
    bound_loss_coef=1.0,
    action_head_init_scale=0.01,
  )


def _model_cfg(
  activation: str, *, init_std: float | None = None, architecture: str | None = None
) -> RslRlModelCfg:
  cfg = RslRlModelCfg(
    hidden_dims=(256, 256, 128), activation=activation, obs_normalization=True
  )
  if init_std is not None:
    cfg.distribution_cfg = {
      "class_name": "GaussianDistribution",
      "init_std": init_std,
      "std_type": "log",
      "std_range": (0.0, MAX_STD),
    }
  if architecture is not None:
    cfg.class_name = "vbrl.vision.model:VisionModel"
    cfg.cnn_cfg = {"architecture": architecture}
  return cfg


def _runner_params(task_id: str, task: str, kind: str) -> dict[str, Any]:
  name = task_id.removeprefix("Mjlab-")
  if len(name) > WANDB_TAG_MAX_LENGTH:
    raise ValueError(f"{name!r} exceeds W&B's {WANDB_TAG_MAX_LENGTH}-character tags.")
  return {
    "seed": 0,
    "experiment_name": f"{task}_{kind}",
    "run_name": name,
    "wandb_tags": (name, task, kind),
    "save_interval": 100,
    "clip_actions": 1.0,
  }


def teacher_cfg(
  task_id: str,
  task: str,
  *,
  algorithm: VisualPpoCfg,
  max_iterations: int,
  num_steps_per_env: int = 16,
  activation: str = "relu",
) -> VbrlOnPolicyRunnerCfg:
  return VbrlOnPolicyRunnerCfg(
    **_runner_params(task_id, task, "state"),
    num_steps_per_env=num_steps_per_env,
    max_iterations=max_iterations,
    actor=_model_cfg(activation, init_std=TEACHER_INIT_STD),
    critic=_model_cfg(activation),
    algorithm=algorithm,
  )


def student_cfg(
  task_id: str,
  task: str,
  architecture: str,
  *,
  max_iterations: int,
  activation: str = "relu",
  evaluation_scenes: tuple[str, ...] = EVALUATION_SCENES,
) -> DistillationRunnerCfg:
  return DistillationRunnerCfg(
    **_runner_params(task_id, task, "distillation"),
    num_steps_per_env=16,
    max_iterations=max_iterations,
    obs_groups={"student": ("actor", "camera"), "teacher": ("teacher",)},
    student=_model_cfg(
      activation, init_std=STUDENT_INIT_STD, architecture=architecture
    ),
    teacher=_model_cfg(activation, init_std=TEACHER_INIT_STD),
    evaluation_scenes=evaluation_scenes,
  )


def end_to_end_cfg(
  task_id: str,
  task: str,
  architecture: str,
  *,
  algorithm: VisualPpoCfg,
  max_iterations: int,
  activation: str = "relu",
  evaluation_scenes: tuple[str, ...] = EVALUATION_SCENES,
) -> VbrlOnPolicyRunnerCfg:
  algorithm.gradient_accumulation_steps = 8
  cfg = VbrlOnPolicyRunnerCfg(
    **_runner_params(task_id, task, "end_to_end"),
    num_steps_per_env=16,
    max_iterations=max_iterations,
    obs_groups={"actor": ("actor", "camera"), "critic": ("critic",)},
    actor=_model_cfg(activation, init_std=TEACHER_INIT_STD, architecture=architecture),
    critic=_model_cfg(activation),
    algorithm=algorithm,
    evaluation_scenes=evaluation_scenes,
  )
  cfg.save_interval = 500
  return cfg


__all__ = ["end_to_end_cfg", "pushing_ppo_cfg", "student_cfg", "teacher_cfg"]
