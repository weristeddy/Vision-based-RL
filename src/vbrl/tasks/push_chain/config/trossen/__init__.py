from mjlab.tasks.registry import register_mjlab_task

from vbrl.training.runner import VbrlDistillationRunner, VbrlOnPolicyRunner

from .env_cfgs import (
  trossen_push_chain_state_env_cfg,
  trossen_push_chain_visual_env_cfg,
)
from .rl_cfg import (
  trossen_push_chain_end_to_end_cfg,
  trossen_push_chain_student_cfg,
  trossen_push_chain_teacher_cfg,
)


def _teacher(task_id: str, *, num_links: int) -> None:
  register_mjlab_task(
    task_id,
    trossen_push_chain_state_env_cfg(num_links=num_links),
    trossen_push_chain_state_env_cfg(num_links=num_links, play=True),
    trossen_push_chain_teacher_cfg(task_id),
    VbrlOnPolicyRunner,
  )


def _student(task_id: str, architecture: str, *, image_goal: bool = False) -> None:
  register_mjlab_task(
    task_id,
    trossen_push_chain_visual_env_cfg(image_goal=image_goal),
    trossen_push_chain_visual_env_cfg(image_goal=image_goal, play=True),
    trossen_push_chain_student_cfg(task_id, architecture),
    VbrlDistillationRunner,
  )


def _end_to_end(task_id: str, architecture: str) -> None:
  register_mjlab_task(
    task_id,
    trossen_push_chain_visual_env_cfg(image_goal=True, distill=False),
    trossen_push_chain_visual_env_cfg(image_goal=True, distill=False, play=True),
    trossen_push_chain_end_to_end_cfg(task_id, architecture),
    VbrlOnPolicyRunner,
  )


_teacher("Mjlab-PushChain3-State-Trossen", num_links=3)
_teacher("Mjlab-PushChain4-State-Trossen", num_links=4)
_student("Mjlab-PushChain3-WoodTable-DinoV2ViTS14-AfaFull6-Trossen", "DinoV2ViTS14-AfaFull6")
_student("Mjlab-PushChain3-WoodTable-DinoV2ViTS14-Global-Trossen", "DinoV2ViTS14-Global")
_student("Mjlab-PushChain3-WoodTable-R3MResNet50-AfaFull32-Trossen", "R3MResNet50-AfaFull32")
_student("Mjlab-PushChain3-WoodTable-R3MResNet50-Global-Trossen", "R3MResNet50-Global")
_student("Mjlab-PushChain3-WoodTable-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu")
_student("Mjlab-PushChain3-WoodTable-CompactVit-Svea-Trossen", "CompactVit-Svea")
_student("Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-AfaFull6-Trossen", "DinoV2ViTS14-AfaFull6", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-DinoV3ViTS16-AfaFull6-Trossen", "DinoV3ViTS16-AfaFull6", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-Global-Trossen", "DinoV2ViTS14-Global", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-AfaFull32-Trossen", "R3MResNet50-AfaFull32", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-Global-Trossen", "R3MResNet50-Global", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50L3-AfaFull16-Trossen", "R3MResNet50L3-AfaFull16", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu", image_goal=True)
_student("Mjlab-PushChain3-WoodTableImageGoal-CompactVit-Svea-Trossen", "CompactVit-Svea", image_goal=True)
_end_to_end("Mjlab-PushChain3-WoodTableImageGoalE2E-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu")
