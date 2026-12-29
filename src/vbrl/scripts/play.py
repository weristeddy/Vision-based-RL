from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
import tyro
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.viewer import ViserPlayViewer
from mjlab.viewer.viser import scene as viser_scene

from vbrl.evaluation.recording import record as record_video
from vbrl.runtime import default_device, find_checkpoint, load_runner, play_env_cfg


def show_randomized_textures() -> None:
  fields = {"mat_texid", "geom_matid"}
  viser_scene._VISER_APPEARANCE_HANDLE_FIELDS |= fields
  viser_scene._VISER_BAKED_HANDLE_FIELDS |= fields
  fingerprint = viser_scene.MjlabViserScene._geom_subgroup_visual_fingerprint

  def with_textures(model: Any, geom_ids: Any, is_mocap: bool) -> tuple:
    materials = [int(model.geom_matid[geom]) for geom in geom_ids]
    textures = tuple(
      model.mat_texid[m].tobytes() if m >= 0 else None for m in materials
    )
    return fingerprint(model, geom_ids, is_mocap), textures

  viser_scene.MjlabViserScene._geom_subgroup_visual_fingerprint = staticmethod(
    with_textures
  )


def play(
  task_id: tyro.conf.Positional[str],
  agent: Literal["trained", "zero", "random"] = "trained",
  checkpoint_file: Path | None = None,
  wandb_run_path: str | None = None,
  wandb_checkpoint_name: str | None = None,
  scene: str | None = None,
  goal: tuple[float, float, float] | None = None,
  num_envs: int = 1,
  seed: int = 0,
  record: Path | None = None,
  record_steps: int = 300,
  max_steps: int | None = None,
  host: str = "0.0.0.0",
  port: int = 8080,
  device: str = default_device(),
) -> None:
  cfg = play_env_cfg(task_id, num_envs=num_envs, seed=seed, scene=scene)
  if record:
    cfg.events.pop("light_intensity", None)
  if goal:
    x, y, yaw = goal
    command = cfg.commands["push_goal"]
    command.target_position_range.x = (x, x)
    command.target_position_range.y = (y, y)
    command.target_yaw_range = (yaw, yaw)

  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg, device), clip_actions=load_rl_cfg(task_id).clip_actions
  )
  if agent == "trained":
    checkpoint = find_checkpoint(
      task_id,
      checkpoint_file=checkpoint_file,
      wandb_run_path=wandb_run_path,
      wandb_checkpoint_name=wandb_checkpoint_name,
    )
    policy = load_runner(env, task_id, checkpoint, device).get_inference_policy(device)
  else:
    scale = 1.0 if agent == "random" else 0.0
    shape = (num_envs, env.num_actions)

    def policy(_: Any) -> torch.Tensor:
      return scale * (2.0 * torch.rand(shape, device=device) - 1.0)

  if record:
    record_video(env, policy, record, steps=record_steps)
    print(f"Wrote {record}")
  else:
    show_randomized_textures()
    server = viser.ViserServer(host=host, port=port, label="vision-based-rl")
    ViserPlayViewer(env, policy, viser_server=server).run(num_steps=max_steps)
    server.stop()
  env.close()


def main() -> None:
  tyro.cli(play, prog="vbrl-play")


if __name__ == "__main__":
  main()
