from __future__ import annotations

from pathlib import Path

import tyro
import wandb
from mjlab.tasks.registry import load_rl_cfg

from vbrl.evaluation.checkpoints import (
  evaluate_curve,
  evaluate_scenes,
  log_results,
  saved_checkpoints,
  write_results,
)
from vbrl.runtime import default_device, find_checkpoint


def evaluate(
  task_id: tyro.conf.Positional[str],
  run_dir: Path | None = None,
  checkpoint: Path | None = None,
  wandb_run_path: str | None = None,
  scenes: tuple[str, ...] | None = None,
  log: bool = False,
  output: Path = Path("artifacts/evaluation"),
  device: str = default_device(),
) -> None:
  checkpoints = saved_checkpoints(run_dir) if run_dir else []
  final = (
    checkpoints[-1]
    if checkpoints
    else find_checkpoint(
      task_id, checkpoint_file=checkpoint, wandb_run_path=wandb_run_path
    )
  )
  if scenes is None:
    scenes = load_rl_cfg(task_id).evaluation_scenes

  curve = evaluate_curve(task_id, checkpoints, device=device) if checkpoints else []
  rows, colours = evaluate_scenes(task_id, final, scenes, device=device)
  directory = output / final.parent.name
  write_results(directory, curve, rows, colours)
  for row in rows:
    print(f"{row['scene']:<20} success {row['success']:.1%}")
  print(f"Results are in {directory}")

  if log:
    if wandb_run_path is None:
      raise ValueError("--log needs --wandb-run-path.")
    entity, project, run_id = wandb_run_path.split("/")
    with wandb.init(entity=entity, project=project, id=run_id, resume="must") as run:
      log_results(run, curve, rows, colours)


def main() -> None:
  tyro.cli(evaluate, prog="vbrl-evaluate")


if __name__ == "__main__":
  main()
