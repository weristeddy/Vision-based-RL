from __future__ import annotations

import shutil
from pathlib import Path

import tyro
import wandb

from vbrl.deployment.config import load_task


def fetch(
  task: tyro.conf.Positional[Path],
  project: str = "eduard-nicolae-robot-learning/mjlab",
) -> None:
  cfg = load_task(task)
  api = wandb.Api()
  for policy, run_id in cfg.policies.items():
    path = cfg.onnx_file(policy)
    if not path.is_file():
      files = api.run(f"{project}/{run_id}").files()
      onnx = next(file for file in files if file.name.endswith(".onnx"))
      folder = path.parent / run_id
      onnx.download(root=str(folder), replace=True)
      (folder / onnx.name).replace(path)
      shutil.rmtree(folder)
    print(f"{policy:24s} {run_id}  {path}")


if __name__ == "__main__":
  tyro.cli(fetch)
