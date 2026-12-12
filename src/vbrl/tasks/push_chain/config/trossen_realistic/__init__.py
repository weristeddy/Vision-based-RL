from mjlab.tasks.registry import register_mjlab_task

from vbrl.training.runner import VbrlDistillationRunner, VbrlOnPolicyRunner
from vbrl.vision.architectures import ARCHITECTURES

from .env_cfgs import (
  trossen_realistic_push_chain_rgb_env_cfg,
  trossen_realistic_push_chain_state_env_cfg,
)
from .rl_cfg import (
  trossen_realistic_push_chain_rgb_distillation_runner_cfg,
  trossen_realistic_push_chain_rgb_ppo_runner_cfg,
  trossen_realistic_push_chain_state_ppo_runner_cfg,
)


def _distill(
  task_id: str, architecture: str, scene: str, image_goal: bool = False
) -> None:
  env = {"scene": scene, "image_goal": image_goal}
  register_mjlab_task(
    task_id,
    trossen_realistic_push_chain_rgb_env_cfg(**env),
    trossen_realistic_push_chain_rgb_env_cfg(**env, play=True),
    trossen_realistic_push_chain_rgb_distillation_runner_cfg(
      task_id, ARCHITECTURES[architecture]
    ),
    VbrlDistillationRunner,
  )


def _e2e(task_id: str, architecture: str, scene: str) -> None:
  env = {"scene": scene, "image_goal": True, "distill": False}
  register_mjlab_task(
    task_id,
    trossen_realistic_push_chain_rgb_env_cfg(**env),
    trossen_realistic_push_chain_rgb_env_cfg(**env, play=True),
    trossen_realistic_push_chain_rgb_ppo_runner_cfg(
      task_id, ARCHITECTURES[architecture]
    ),
    VbrlOnPolicyRunner,
  )


def _state(task_id: str, num_links: int) -> None:
  register_mjlab_task(
    task_id,
    trossen_realistic_push_chain_state_env_cfg(num_links=num_links),
    trossen_realistic_push_chain_state_env_cfg(num_links=num_links, play=True),
    trossen_realistic_push_chain_state_ppo_runner_cfg(task_id),
    VbrlOnPolicyRunner,
  )


_distill("Mjlab-PushChain3-WoodTable-DinoV2ViTS14-AfaFull6-Trossen", "DinoV2ViTS14-AfaFull6", "real_texture_wood")
_distill("Mjlab-PushChain3-WoodTable-DinoV2ViTS14-Global-Trossen", "DinoV2ViTS14-Global", "real_texture_wood")
_distill("Mjlab-PushChain3-WoodTable-R3MResNet50-AfaFull32-Trossen", "R3MResNet50-AfaFull32", "real_texture_wood")
_distill("Mjlab-PushChain3-WoodTable-R3MResNet50-Global-Trossen", "R3MResNet50-Global", "real_texture_wood")
_distill("Mjlab-PushChain3-WoodTable-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu", "real_texture_wood")
_distill("Mjlab-PushChain3-WoodTable-CompactVit-Svea-Trossen", "CompactVit-Svea", "real_texture_wood")
_distill("Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-AfaFull6-Trossen", "DinoV2ViTS14-AfaFull6", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-DinoV3ViTS16-AfaFull6-Trossen", "DinoV3ViTS16-AfaFull6", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-Global-Trossen", "DinoV2ViTS14-Global", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-AfaFull32-Trossen", "R3MResNet50-AfaFull32", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-Global-Trossen", "R3MResNet50-Global", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50L3-AfaFull16-Trossen", "R3MResNet50L3-AfaFull16", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu", "real_texture_wood", image_goal=True)
_distill("Mjlab-PushChain3-WoodTableImageGoal-CompactVit-Svea-Trossen", "CompactVit-Svea", "real_texture_wood", image_goal=True)
_state("Mjlab-PushChain3-State-Trossen", 3)
_state("Mjlab-PushChain4-State-Trossen", 4)
_e2e("Mjlab-PushChain3-WoodTableImageGoalE2E-NatureCnn-FlattenRelu-Trossen", "NatureCnn-FlattenRelu", "real_texture_wood")
