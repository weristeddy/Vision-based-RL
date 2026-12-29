from __future__ import annotations

from vbrl.scenes.presets import EVALUATION_SCENES
from vbrl.tasks.lift_cube.lift_cube_env_cfg import STEPS_PER_ITERATION
from vbrl.tasks.utils.rl_cfg import end_to_end_cfg, student_cfg, teacher_cfg
from vbrl.training.distillation import DistillationRunnerCfg
from vbrl.training.ppo import VisualPpoCfg
from vbrl.training.runner import VbrlOnPolicyRunnerCfg

SCENES = tuple(scene for scene in EVALUATION_SCENES if scene != "goal_color_sweep")


def _ppo_cfg() -> VisualPpoCfg:
  return VisualPpoCfg(
    num_learning_epochs=4,
    num_mini_batches=8,
    learning_rate=3.5e-4,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    entropy_coef=0.005,
    desired_kl=0.01,
    bound_loss_coef=1.0,
    action_head_init_scale=0.01,
  )


def trossen_lift_cube_teacher_cfg(task_id: str) -> VbrlOnPolicyRunnerCfg:
  return teacher_cfg(
    task_id,
    "lift_cube",
    algorithm=_ppo_cfg(),
    max_iterations=1_500,
    num_steps_per_env=STEPS_PER_ITERATION,
    activation="elu",
  )


def trossen_lift_cube_student_cfg(
  task_id: str, architecture: str
) -> DistillationRunnerCfg:
  return student_cfg(
    task_id,
    "lift_cube",
    architecture,
    max_iterations=3_000,
    activation="elu",
    evaluation_scenes=SCENES,
  )


def trossen_lift_cube_end_to_end_cfg(
  task_id: str, architecture: str
) -> VbrlOnPolicyRunnerCfg:
  return end_to_end_cfg(
    task_id,
    "lift_cube",
    architecture,
    algorithm=_ppo_cfg(),
    max_iterations=3_500,
    activation="elu",
    evaluation_scenes=SCENES,
  )


__all__ = [
  "trossen_lift_cube_end_to_end_cfg",
  "trossen_lift_cube_student_cfg",
  "trossen_lift_cube_teacher_cfg",
]
