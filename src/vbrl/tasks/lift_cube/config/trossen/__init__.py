from mjlab.tasks.registry import register_mjlab_task

from vbrl.training.runner import VbrlDistillationRunner, VbrlOnPolicyRunner

from .env_cfgs import trossen_lift_cube_state_env_cfg, trossen_lift_cube_visual_env_cfg
from .rl_cfg import (
  trossen_lift_cube_end_to_end_cfg,
  trossen_lift_cube_student_cfg,
  trossen_lift_cube_teacher_cfg,
)


def _teacher(task_id: str) -> None:
  register_mjlab_task(
    task_id,
    trossen_lift_cube_state_env_cfg(),
    trossen_lift_cube_state_env_cfg(play=True),
    trossen_lift_cube_teacher_cfg(task_id),
    VbrlOnPolicyRunner,
  )


def _student(task_id: str, architecture: str) -> None:
  register_mjlab_task(
    task_id,
    trossen_lift_cube_visual_env_cfg(),
    trossen_lift_cube_visual_env_cfg(play=True),
    trossen_lift_cube_student_cfg(task_id, architecture),
    VbrlDistillationRunner,
  )


def _end_to_end(task_id: str, architecture: str) -> None:
  register_mjlab_task(
    task_id,
    trossen_lift_cube_visual_env_cfg(distill=False),
    trossen_lift_cube_visual_env_cfg(distill=False, play=True),
    trossen_lift_cube_end_to_end_cfg(task_id, architecture),
    VbrlOnPolicyRunner,
  )


_teacher("Mjlab-LiftCube-State-Trossen")
_student("Mjlab-LiftCube-WoodTable-DinoV2ViTS14-AfaFull6-Trossen", "DinoV2ViTS14-AfaFull6")
_student("Mjlab-LiftCube-WoodTable-DinoV2ViTS14-Global-Trossen", "DinoV2ViTS14-Global")
_student("Mjlab-LiftCube-WoodTable-R3MResNet50-AfaFull32-Trossen", "R3MResNet50-AfaFull32")
_student("Mjlab-LiftCube-WoodTable-R3MResNet50-Global-Trossen", "R3MResNet50-Global")
_student("Mjlab-LiftCube-WoodTable-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu")
_student("Mjlab-LiftCube-WoodTable-CompactVit-Svea-Trossen", "CompactVit-Svea")
_end_to_end("Mjlab-LiftCube-WoodTableE2E-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu")
