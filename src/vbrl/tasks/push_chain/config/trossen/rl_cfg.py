from __future__ import annotations

from vbrl.tasks.utils.rl_cfg import (
  end_to_end_cfg,
  pushing_ppo_cfg,
  student_cfg,
  teacher_cfg,
)
from vbrl.training.distillation import DistillationRunnerCfg
from vbrl.training.runner import VbrlOnPolicyRunnerCfg


def trossen_push_chain_teacher_cfg(task_id: str) -> VbrlOnPolicyRunnerCfg:
  return teacher_cfg(
    task_id, "push_chain", algorithm=pushing_ppo_cfg(), max_iterations=8_000
  )


def trossen_push_chain_student_cfg(
  task_id: str, architecture: str
) -> DistillationRunnerCfg:
  return student_cfg(task_id, "push_chain", architecture, max_iterations=8_000)


def trossen_push_chain_end_to_end_cfg(
  task_id: str, architecture: str
) -> VbrlOnPolicyRunnerCfg:
  return end_to_end_cfg(
    task_id,
    "push_chain",
    architecture,
    algorithm=pushing_ppo_cfg(),
    max_iterations=37_000,
  )


__all__ = [
  "trossen_push_chain_end_to_end_cfg",
  "trossen_push_chain_student_cfg",
  "trossen_push_chain_teacher_cfg",
]
