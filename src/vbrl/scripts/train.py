from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mjlab
import torchrunx
import tyro
import wandb
from mjlab.scripts.train import TrainConfig as MjlabTrainConfig
from mjlab.scripts.train import run_train
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.gpu import select_gpus

from vbrl.evaluation.checkpoints import (
  evaluate_curve,
  evaluate_scenes,
  log_results,
  saved_checkpoints,
  write_results,
)
from vbrl.runtime import default_device
from vbrl.tasks import vbrl_task_ids

WORKER_ENV = (
  "VBRL*",
  "WANDB*",
  "WARP*",
  "MUJOCO*",
  "SSL*",
  "REQUESTS*",
  "CURL*",
  "HF*",
  "TRANSFORMERS*",
  "MPLBACKEND",
  "PYOPENGL*",
  "SLURM*",
)


@dataclass(frozen=True)
class TrainConfig(MjlabTrainConfig):
  label: str = ""
  evaluate: bool = True

  @staticmethod
  def from_task(task_id: str) -> TrainConfig:
    return TrainConfig(env=load_env_cfg(task_id), agent=load_rl_cfg(task_id))


def launch(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  gpus, count = select_gpus(cfg.gpu_ids)
  os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus or []))
  if count <= 1:
    run_train(task_id, cfg, log_dir)
    return
  os.environ.setdefault(
    "TORCHRUNX_LOG_DIR", cfg.torchrunx_log_dir or str(log_dir / "torchrunx")
  )
  logging.basicConfig(level=logging.INFO)
  torchrunx.Launcher(
    hostnames=["localhost"],
    workers_per_host=count,
    backend=None,
    copy_env_vars=(*torchrunx.DEFAULT_ENV_VARS_FOR_COPY, *WORKER_ENV),
  ).run(run_train, task_id, cfg, log_dir)


def finish(task_id: str, cfg: TrainConfig, log_dir: Path, *, upload: bool) -> None:
  checkpoints = saved_checkpoints(log_dir)
  final = checkpoints[-1]
  curve, scenes, colours = [], [], []
  if cfg.evaluate:
    device = default_device()
    curve = evaluate_curve(task_id, checkpoints, device=device)
    scenes, colours = evaluate_scenes(
      task_id, final, cfg.agent.evaluation_scenes, device=device
    )
    write_results(log_dir, curve, scenes, colours)
    for checkpoint in checkpoints[:-1]:
      checkpoint.unlink()
  if cfg.agent.logger != "wandb":
    return
  with wandb.init(
    project=cfg.agent.wandb_project,
    entity=os.environ.get("WANDB_USERNAME"),
    id=os.environ["WANDB_RUN_ID"],
    resume="must",
  ) as run:
    log_results(run, curve, scenes, colours)
    if upload:
      for path in (final, log_dir / f"{log_dir.name}.onnx"):
        run.save(str(path), base_path=str(log_dir))


def main() -> None:
  task_id, arguments = tyro.cli(
    tyro.extras.literal_type_from_choices(vbrl_task_ids()),
    prog="vbrl-train",
    add_help=len(sys.argv) <= 2,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  cfg = tyro.cli(
    TrainConfig,
    args=arguments,
    default=TrainConfig.from_task(task_id),
    prog=f"vbrl-train {task_id}",
    config=mjlab.TYRO_FLAGS,
  )
  if cfg.label:
    cfg.agent.wandb_tags += (cfg.label,)
    cfg.agent.run_name = f"{cfg.label}_{cfg.agent.run_name}"
  os.environ.setdefault("WANDB_RUN_ID", wandb.util.generate_id())
  os.environ.setdefault("WANDB_RUN_GROUP", cfg.agent.run_name)

  upload, cfg.agent.upload_model = cfg.agent.upload_model, False
  name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{cfg.agent.run_name}"
  log_dir = (Path(cfg.log_root) / cfg.agent.experiment_name / name).resolve()
  launch(task_id, cfg, log_dir)
  finish(task_id, cfg, log_dir, upload=upload)


if __name__ == "__main__":
  main()
