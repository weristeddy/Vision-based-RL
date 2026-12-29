from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.viewer import ViewerConfig
from mjlab.viewer.offscreen_renderer import OffscreenRenderer

from vbrl.scenes.presets import TABLE_CENTER

AZIMUTH_DEG = 180.0
ELEVATION_DEG = -20.0
SCENE_PADDING_M = 1.4
VIDEO_SIZE, GIF_SIZE = (1280, 720), (640, 360)
GIF_FPS = 25


def _grid_camera(env: ManagerBasedRlEnv, width: int, height: int) -> ViewerConfig:
  origins = env.scene.env_origins
  low, high = origins.amin(dim=0), origins.amax(dim=0)
  x, y, _ = ((low + high) / 2.0).tolist()
  span = torch.linalg.vector_norm((high - low)[:2]).item() + SCENE_PADDING_M
  fovy = env.cfg.viewer.fovy or env.sim.mj_model.vis.global_.fovy
  half_width = math.tan(math.radians(fovy) / 2.0) * width / height
  return replace(
    env.cfg.viewer,
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(x + TABLE_CENTER[0], y + TABLE_CENTER[1], 0.0),
    distance=span / (2.0 * half_width),
    elevation=ELEVATION_DEG,
    azimuth=AZIMUTH_DEG,
    width=width,
    height=height,
    max_extra_envs=env.num_envs - 1,
  )


def record(env: RslRlVecEnvWrapper, policy: Any, path: Path, *, steps: int) -> None:
  base = env.unwrapped
  gif = path.suffix == ".gif"
  control_hz = round(1.0 / base.step_dt)
  fps = min(GIF_FPS, control_hz) if gif else control_hz
  renderer = OffscreenRenderer(
    model=base.sim.mj_model,
    cfg=_grid_camera(base, *(GIF_SIZE if gif else VIDEO_SIZE)),
    scene=base.scene,
    sim_model=base.sim.model,
    expanded_fields=base.sim.expanded_fields,
  )
  renderer.initialize()

  def draw_goals(visualizer: Any) -> None:
    visualizer.show_all_envs = True
    base.update_visualizers(visualizer)

  path.parent.mkdir(parents=True, exist_ok=True)
  observations, _ = env.reset()
  with imageio.get_writer(path, fps=fps) as writer:
    for _ in range(steps):
      renderer.update(base.sim.data, debug_vis_callback=draw_goals)
      writer.append_data(renderer.render())
      with torch.inference_mode():
        actions = policy(observations)
      observations = env.step(actions)[0]
  renderer.close()


__all__ = ["record"]
