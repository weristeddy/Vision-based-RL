from __future__ import annotations

from typing import Any

from vbrl.analysis.appendix.common import E2E_GROUP, OUT, TASKS, group_runs, run
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plot_style import TASKS as STYLE

METRICS = ("success", "final_success", "overlap")


def runs() -> list[dict]:
  # The end-to-end PPO baselines (Scratch CNN from pixels) that exist in W&B: their
  # final evaluation in the training distribution (eval/*) and in wood049 (final/*).
  out = []
  for run_id in group_runs(E2E_GROUP):
    found = run(run_id)
    task = next(t for t in TASKS if f"_{STYLE[t].wandb}-" in found["group"])
    summary = found["summary"]
    row: dict[str, Any] = {
      "task": task,
      "run": run_id,
      "seed": found["config"]["train_cfg"]["seed"],
      "iterations": found["config"]["train_cfg"]["max_iterations"],
      "runtime_h": summary.get("_runtime", 0) / 3600,
      "gpus": found["config"]["train_cfg"]["multi_gpu"]["world_size"],
    }
    for metric in METRICS:
      for prefix in ("eval", "final/wood049"):
        key = f"{prefix}/{metric}"
        if key in summary:
          row[key.replace("/", "_")] = summary[key]
    out.append(row)
  return sorted(out, key=lambda r: (TASKS.index(r["task"]), r["seed"]))


def build() -> list:
  rows = runs()
  missing = [t for t in TASKS if not any(r["task"] == t for r in rows)]
  path = write_csv(OUT / "e2e_runs.csv", rows)
  for task in missing:
    print(f"end-to-end: no run for {task}")
  return [path]


__all__ = ["build", "runs"]
