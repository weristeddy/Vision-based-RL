from __future__ import annotations

from mjlab.rl import RslRlModelCfg

from vbrl.scenes.presets import EVALUATION_SCENES
from vbrl.tasks.utils import wandb_task_tag
from vbrl.training.distillation import DistillationRunnerCfg, VisualDistillationCfg
from vbrl.training.ppo import VisualPpoCfg
from vbrl.training.runner import VbrlOnPolicyRunnerCfg
from vbrl.vision.config import VisionConfig

STATE_TASK_ID = "Mjlab-PushT-State-Trossen"
_DISTILLATION_MAX_ITERATIONS = 8000
# End-to-end PPO: teacher (2.6 h) and Scratch CNN student (3.6 h, 8k iterations) took
# 6.2 GPU-hours; at the student's pace that is ~14k iterations. The comparison is cut
# at the budget on the run's own clock.
_E2E_MAX_ITERATIONS = 14000
E2E_SAVE_INTERVAL = 500
_NETWORK = {
  "hidden_dims": (256, 256, 128),
  "activation": "relu",
  "obs_normalization": True,
}
# Above std ~1 the +/-1 clip hides further noise, so nothing pulls a weakly used
# joint's std back down and the entropy bonus drove one to 1e6 in visual runs.
# The ceiling sits above init_std so a used joint never touches the hard clamp.
_GAUSSIAN = {
  "class_name": "GaussianDistribution",
  "init_std": 1.0,
  "std_type": "log",
  "std_range": (0.0, 1.5),
}


def _algorithm(**vision_batching) -> VisualPpoCfg:
  return VisualPpoCfg(
    num_learning_epochs=4,
    num_mini_batches=16,
    learning_rate=0.0001,
    schedule="fixed",
    # Horizon 1/(1-gamma) = 267 steps (13 s at 20 Hz) against the 200-step
    # episode. lam stays
    # at 0.9: at 0.95 the GAE window (1/(1-gamma*lam)) runs past
    # num_steps_per_env, so every advantage leans on the value bootstrap
    # instead of observed reward.
    gamma=0.99625,
    lam=0.9,
    entropy_coef=0.005,
    action_head_init_scale=0.01,
    bound_loss_coef=1.0,
    # ManiSkill3's value. At 0.05 the early stop fired on 97.9% of iterations
    # and threw away 71% of the update budget (36.8 of 128 performed).
    desired_kl=0.1,
    max_grad_norm=0.5,
    value_loss_coef=0.5,
    use_clipped_value_loss=False,
    clip_param=0.2,
    normalize_advantage_per_mini_batch=True,
    optimizer="adam",
    share_cnn_encoders=False,
    early_stop_kl=True,
    **vision_batching,
  )


def trossen_realistic_push_t_state_ppo_runner_cfg() -> VbrlOnPolicyRunnerCfg:
  return VbrlOnPolicyRunnerCfg(
    seed=0,
    num_steps_per_env=16,
    max_iterations=8000,
    obs_groups={
      "actor": ("actor",),
      "critic": ("critic",),
    },
    save_interval=100,
    experiment_name="push_t_state_trossen_realistic_sim2real_dr",
    run_name=wandb_task_tag(STATE_TASK_ID),
    logger="wandb",
    wandb_project="mjlab",
    wandb_tags=(
      wandb_task_tag(STATE_TASK_ID),
      "push_t",
      "state",
      "success_90",
      "sim2real_dr",
    ),
    clip_actions=1.0,
    upload_model=True,
    actor=RslRlModelCfg(**_NETWORK, distribution_cfg=_GAUSSIAN, class_name="MLPModel"),
    critic=RslRlModelCfg(**_NETWORK, class_name="MLPModel"),
    algorithm=_algorithm(),
  )


def rgb_ppo_runner_cfg(
  task_id: str,
  vision: VisionConfig,
  *,
  task: str,
  max_iterations: int,
  algorithm: VisualPpoCfg,
  evaluation_scenes: tuple[str, ...],
  network: dict,
) -> VbrlOnPolicyRunnerCfg:
  # End-to-end PPO from pixels, the baseline to teacher-student: the teacher's
  # algorithm and rewards, the image actor trained from scratch, the critic on the
  # privileged state. max_iterations covers the GPU-hours of teacher and student.
  return VbrlOnPolicyRunnerCfg(
    seed=0,
    num_steps_per_env=16,
    max_iterations=max_iterations,
    obs_groups={"actor": ("actor", "camera"), "critic": ("critic",)},
    save_interval=E2E_SAVE_INTERVAL,
    evaluation_scenes=evaluation_scenes,
    experiment_name=f"{task}_rgb_e2e",
    run_name=wandb_task_tag(task_id),
    logger="wandb",
    wandb_project="mjlab",
    wandb_tags=(
      wandb_task_tag(task_id),
      task,
      "rgb",
      "e2e",
      vision.encoder,
      vision.adapter,
    ),
    clip_actions=1.0,
    upload_model=True,
    actor=RslRlModelCfg(
      **network,
      cnn_cfg={"vision": vision.asdict(), "latent_batchnorm": False},
      distribution_cfg=_GAUSSIAN,
      class_name="vbrl.vision.model:VisionModel",
    ),
    critic=RslRlModelCfg(**network, class_name="MLPModel"),
    algorithm=algorithm,
  )


def trossen_realistic_push_t_rgb_ppo_runner_cfg(
  task_id: str, vision: VisionConfig
) -> VbrlOnPolicyRunnerCfg:
  return rgb_ppo_runner_cfg(
    task_id,
    vision,
    task="push_t",
    max_iterations=_E2E_MAX_ITERATIONS,
    algorithm=_algorithm(
      cache_frozen_features=vision.frozen, gradient_accumulation_steps=8
    ),
    evaluation_scenes=EVALUATION_SCENES,
    network=_NETWORK,
  )


def trossen_realistic_push_t_rgb_distillation_runner_cfg(
  task_id: str, vision: VisionConfig
) -> DistillationRunnerCfg:
  return DistillationRunnerCfg(
    seed=0,
    num_steps_per_env=16,
    max_iterations=_DISTILLATION_MAX_ITERATIONS,
    obs_groups={"student": ("actor", "camera"), "teacher": ("teacher",)},
    save_interval=100,
    evaluation_scenes=EVALUATION_SCENES,
    experiment_name="push_t_rgb_distillation",
    run_name=wandb_task_tag(task_id),
    logger="wandb",
    wandb_project="mjlab",
    wandb_tags=(
      wandb_task_tag(task_id),
      "push_t",
      "rgb",
      "distillation",
      vision.encoder,
      vision.adapter,
    ),
    clip_actions=1.0,
    upload_model=True,
    student=RslRlModelCfg(
      **_NETWORK,
      cnn_cfg={"vision": vision.asdict(), "latent_batchnorm": False},
      distribution_cfg={**_GAUSSIAN, "init_std": 0.1},
      class_name="vbrl.vision.model:VisionModel",
    ),
    teacher=RslRlModelCfg(
      **_NETWORK, distribution_cfg=_GAUSSIAN, class_name="MLPModel"
    ),
    algorithm=VisualDistillationCfg(),
  )


__all__ = [
  "E2E_SAVE_INTERVAL",
  "STATE_TASK_ID",
  "rgb_ppo_runner_cfg",
  "trossen_realistic_push_t_rgb_ppo_runner_cfg",
  "trossen_realistic_push_t_rgb_distillation_runner_cfg",
  "trossen_realistic_push_t_state_ppo_runner_cfg",
]
