from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from vbrl.runtime import find_checkpoint, load_runner, play_env_cfg
from vbrl.vision.model import VisionModel

INK = "#333333"
COLORS = {
  "NatureCnn-FlattenRelu": "#e87ba4",
  "CompactVit-Svea": "#008300",
  "R3MResNet50-Global": "#eda100",
  "R3MResNet50-AfaFull32": "#1baf7a",
  "R3MResNet50L3-AfaFull16": "#8c564b",
  "DinoV2ViTS14-Global": "#eb6834",
  "DinoV2ViTS14-AfaFull6": "#2a78d6",
  "DinoV3ViTS16-AfaFull6": "#6250d6",
}


def architecture(task_id: str) -> str:
  return "-".join(task_id.split("-")[3:-1])


def load_student(task_id: str, run: str, device: str) -> VisionModel:
  source = "checkpoint_file" if run.endswith(".pt") else "wandb_run_path"
  value = Path(run) if run.endswith(".pt") else run
  checkpoint = find_checkpoint(task_id, **{source: value})
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(play_env_cfg(task_id, num_envs=1), device))
  student = load_runner(env, task_id, checkpoint, device).alg._raw_student.eval()
  env.close()
  return student


def encode(student: VisionModel, images: np.ndarray, device: str) -> np.ndarray:
  encoder = student.cnns["camera"]
  with torch.no_grad():
    batches = torch.from_numpy(images).split(256)
    return torch.cat([encoder(batch.to(device)).cpu() for batch in batches]).numpy()


__all__ = ["COLORS", "INK", "architecture", "encode", "load_student"]
