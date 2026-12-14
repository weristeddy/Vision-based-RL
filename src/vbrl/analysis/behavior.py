from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.plot_style import RESULTS, TASKS

OUT = RESULTS / "behavior"
TEACHERS = {"lift_cube": "u6bm8899", "push_t": "auxcyfuo", "push_chain": "yxkvn60y"}
CURVE_METRICS = {
  "lift_cube": ("success", "at_goal"),
  "push_t": ("success", "final_success", "overlap"),
  "push_chain": ("success", "chain_final_success", "chain_overlap"),
}
SWEEP_METRICS = {
  "lift_cube": ("held_at_goal",),
  "push_t": ("overlap", "final_success"),
  "push_chain": ("chain_overlap", "chain_final_success"),
}
REAL_RESULTS = Path("artifacts/real_eval")
REEVALUATION = Path("artifacts/evaluation")
REAL_EVALUATED = ("lift_cube", "push_t", "push_chain")
# Until the fix in scenes.builder.colour_sweep_geoms the Lift-Cube sweep never
# recoloured the cube; W&B holds those runs, the re-evaluation the valid ones.
WANDB_INVALID = {("lift_cube", "object_color_sweep")}
REEVALUATED_SCENES = ("object_color_sweep",)
# Lift-Cube's goal is never in view, so its colour swap only turns the cube green.
EXCLUDED = {("lift_cube", "colour_swap")}


def write_csv(path: Path, rows: list[dict]) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  fields = list(dict.fromkeys(key for row in rows for key in row))
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
  return path


def read_csv(path: Path) -> list[dict]:
  with path.open() as handle:
    return list(csv.DictReader(handle))


def deployed(task: str) -> dict[str, str]:
  path = Path("ckpts/deployment", task, "policies.json")
  return json.loads(path.read_text()) if path.is_file() else {}


# Chain Pushing's students see the goal only as the marker in the image; the
# DINOv3 runs before 75f2baa saw 224 px instead of its native 256 px.
CHAIN_GROUP = (
  r"^distill-yxkvn60y-imagegoal(?P<native>-dinov3-256)?_PushChain3-"
  r"WoodTableImageGoal-(?P<encoder>.+)-Trossen$"
)


def students(task: str) -> list[tuple[Any, str, int]]:
  from vbrl.analysis.final_evaluation import ENTITY_PROJECT, _students

  if task != "push_chain":
    return [
      (run, encoder, seed)
      for run, name, encoder, seed in _students(ENTITY_PROJECT)
      if name == TASKS[task].wandb
    ]
  import re

  import wandb

  out = []
  filters = {"group": {"$regex": "imagegoal"}}
  for run in wandb.Api(timeout=120).runs(ENTITY_PROJECT, filters=filters, per_page=500):
    match = re.match(CHAIN_GROUP, run.group or "")
    if not match or run.state != "finished":
      continue
    encoder = match["encoder"]
    if encoder.startswith("DinoV3") and not match["native"]:
      continue
    out.append((run, encoder, run.config.get("train_cfg", {}).get("seed")))
  return out


def _history(run: Any, metrics: tuple[str, ...]) -> list[dict]:
  keys = ["eval/iteration", *(f"eval/{m}" for m in metrics)]
  rows = []
  for row in run.scan_history(keys=keys, page_size=1000):
    for metric in metrics:
      rows.append(
        {
          "iteration": int(row["eval/iteration"]),
          "metric": metric,
          "value": float(row[f"eval/{metric}"]),
        }
      )
  return rows


def learning_curves(task: str, runs: list) -> list[dict]:
  import wandb

  from vbrl.analysis.final_evaluation import ENTITY_PROJECT

  metrics = CURVE_METRICS[task]
  rows = []
  for run, encoder, seed in runs:
    for row in _history(run, metrics):
      rows.append(
        {"task": task, "variant": encoder, "run": run.id, "seed": seed, **row}
      )
  teacher = wandb.Api(timeout=120).run(f"{ENTITY_PROJECT}/{TEACHERS[task]}")
  present = [m for m in metrics if f"eval/{m}" in teacher.summary.keys()]
  for row in _history(teacher, tuple(present)):
    rows.append(
      {"task": task, "variant": "Teacher", "run": teacher.id, "seed": "", **row}
    )
  return rows


def _summary_rows(run: Any, base: dict) -> list[dict]:
  from vbrl.analysis.final_evaluation import SCENES

  rows = []
  for key, value in run.summary.items():
    parts = key.split("/")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
      continue
    if parts[0] == "eval" and len(parts) == 2 and parts[1] != "iteration":
      scene, metric = "training", parts[1]
    elif len(parts) == 3 and parts[0] == "final" and parts[1] in SCENES:
      scene, metric = parts[1], parts[2]
    else:
      continue
    rows.append(
      {
        **base,
        "scene": scene,
        "metric": metric,
        "value": float(value),
        "source": "wandb",
      }
    )
  return rows


def _reevaluated(run_id: str, base: dict, known: set) -> list[dict]:
  # vbrl-evaluate --scenes real_texture_wood fills metrics eval/* never logged.
  path = REEVALUATION / run_id / "final_evaluation.csv"
  if not path.is_file():
    return []
  rows = []
  for row in read_csv(path):
    for metric, value in row.items():
      if metric in ("scene", "iteration") or (run_id, metric) in known:
        continue
      rows.append(
        {
          **base,
          "scene": "training",
          "metric": metric,
          "value": float(value),
          "source": "reevaluation",
        }
      )
  return rows


def _reevaluated_scenes(run_id: str, base: dict) -> list[dict]:
  rows = []
  for scene in REEVALUATED_SCENES:
    path = REEVALUATION / run_id / scene / "final_evaluation.csv"
    if not path.is_file():
      continue
    for row in read_csv(path):
      for metric, value in row.items():
        if metric not in ("scene", "iteration"):
          rows.append(
            {
              **base,
              "scene": scene,
              "metric": metric,
              "value": float(value),
              "source": "reevaluation",
            }
          )
  return rows


def _keypoints(run_id: str, base: dict) -> list[dict]:
  # analysis.chain_keypoints: Chain Pushing's final mean keypoint distance.
  path = REEVALUATION / run_id / "chain_keypoints.csv"
  if not path.is_file():
    return []
  values = [float(r["keypoint_error_m"]) for r in read_csv(path)]
  return [
    {
      **base,
      "scene": "training",
      "metric": "keypoint_error_m",
      "value": float(np.nanmean(values)),
      "source": "reevaluation",
    }
  ]


def sim_values(task: str, runs: list) -> list[dict]:
  import wandb

  from vbrl.analysis.final_evaluation import ENTITY_PROJECT

  chosen = deployed(task)
  teacher = wandb.Api(timeout=120).run(f"{ENTITY_PROJECT}/{TEACHERS[task]}")
  rows = []
  for run, encoder, seed in [*runs, (teacher, "Teacher", "")]:
    base = {
      "task": task,
      "variant": encoder,
      "run": run.id,
      "seed": seed,
      "deployed": chosen.get(encoder) == run.id,
    }
    found = [
      r for r in _summary_rows(run, base) if (task, r["scene"]) not in WANDB_INVALID
    ]
    known = {(run.id, r["metric"]) for r in found if r["scene"] == "training"}
    rows += found + _reevaluated(run.id, base, known)
    rows += _reevaluated_scenes(run.id, base)
    rows += _keypoints(run.id, base)
  return [r for r in rows if (task, r["scene"]) not in EXCLUDED]


def _reevaluated_sweeps(task: str) -> list[dict]:
  rows = []
  for run, encoder, seed in _sweep_runs(task):
    for scene in REEVALUATED_SCENES:
      path = REEVALUATION / run / scene / "final_colour_sweeps.csv"
      if not path.is_file():
        continue
      for row in read_csv(path):
        for metric in SWEEP_METRICS[task]:
          rows.append(
            {
              "task": task,
              "variant": encoder,
              "run": run,
              "seed": seed,
              "scene": row["scene"],
              "metric": metric,
              "colour": int(row["colour"]),
              "value": float(row[metric]),
            }
          )
  return rows


def _sweep_runs(task: str) -> list[tuple[str, str, Any]]:
  path = OUT / f"sim_{task}.csv"
  if not path.is_file():
    return []
  return list(
    dict.fromkeys(
      (r["run"], r["variant"], r["seed"])
      for r in read_csv(path)
      if r["variant"] != "Teacher"
    )
  )


def _run_sweeps(run: Any) -> list[tuple[str, str, list[float]]]:
  # The 256 per-colour values live in each run's logged table; W&B keeps lists
  # that long out of the run summary.
  import json
  import re
  import tempfile

  out = []
  for artifact in run.logged_artifacts():
    match = re.search(r"final(\w+_color_sweep)per_colour", artifact.name)
    if artifact.type != "run_table" or not match:
      continue
    with tempfile.TemporaryDirectory() as folder:
      artifact.download(root=folder)
      table = json.loads(next(Path(folder).rglob("*.table.json")).read_text())
    data = sorted(table["data"], key=lambda row: row[0])
    for column, metric in enumerate(table["columns"]):
      if metric not in ("colour", "r", "g", "b"):
        values = [
          float("nan") if row[column] is None else float(row[column]) for row in data
        ]
        out.append((match[1], metric, values))
  return out


def colour_sweeps(task: str) -> list[dict]:
  rows = _reevaluated_sweeps(task)
  for run, encoder, seed in students(task):
    for scene, metric, values in _run_sweeps(run):
      if metric not in SWEEP_METRICS[task] or (task, scene) in WANDB_INVALID:
        continue
      for colour, value in enumerate(values):
        rows.append(
          {
            "task": task,
            "variant": encoder,
            "run": run.id,
            "seed": seed,
            "scene": scene,
            "metric": metric,
            "colour": colour,
            "value": value,
          }
        )
  return rows


# The final distance to the goal, per task, in simulation (metric) and on the robot.
DISTANCE = {
  "lift_cube": "tcp_goal_error",
  "push_t": "position_error",
  "push_chain": "keypoint_error_m",
}
DISTANCE_MEANING = {
  "lift_cube": "gripper center to the goal",
  "push_t": "T position to the goal position",
  "push_chain": "mean of the ends and hinges to the goal's",
}


def final_distance(task: str, pose: Any, goal: Any) -> float:
  import math

  if task == "push_chain":
    from vbrl.analysis.chain import pose_keypoint_error

    return pose_keypoint_error(pose, goal)
  return math.hypot(pose[0] - goal[0], pose[1] - goal[1])


def real_trials(task: str) -> list[dict]:
  path = REAL_RESULTS / task / "results.csv"
  if task not in REAL_EVALUATED or not path.is_file():
    return []
  results = read_csv(path)
  goals = {
    goal: json.loads((path.parent / f"goal{goal}" / "goal.json").read_text())["goal"]
    for goal in {r["goal"] for r in results}
    if task != "lift_cube"
  }
  rows = []
  for row in results:
    folder = path.parent / f"goal{row['goal']}" / row["encoder"] / f"run{row['run']}"
    episode = json.loads((folder / "episode.json").read_text())
    trial = {
      "task": task,
      "variant": row["encoder"],
      "goal": int(row["goal"]),
      "start": int(row["run"]),
      "trial": f"goal{row['goal']}/{row['encoder']}/run{row['run']}",
      "policy_run": episode["source_run"],
      "stopped": row["stopped"] == "True",
      "success": row["success"] == "True",
    }
    if task == "lift_cube":
      trial["holding"] = row["holding"] == "True"
      trial["final_distance_m"] = float(row["tcp_goal_error_m"])
    else:
      trial["final_overlap"] = float(row["end_overlap"])
      trial["end_fit_reliable"] = row["end_fit_reliable"] == "True"
      trial["final_distance_m"] = final_distance(
        task, json.loads(row["end_pose"]), goals[row["goal"]]
      )
    trial["distance"] = DISTANCE_MEANING[task]
    rows.append(trial)
  return rows


def peak_vram_gb(run: Any) -> float:
  # NVML's allocated memory per GPU, cut at the last training log so the
  # evaluation after it (and any later local resume) is excluded.
  end = run.history(keys=["Perf/total_fps", "_timestamp"], samples=100000)
  events = run.history(stream="events", samples=100000)
  if end.empty or events.empty:
    return float("nan")
  events = events[events["_timestamp"] <= end["_timestamp"].max()]
  columns = [c for c in events.columns if c.endswith(".memoryAllocatedBytes")]
  if not columns:
    return float("nan")
  return float(events[columns].max().mean()) / 1e9


def training_time(task: str, runs: list) -> list[dict]:
  # W&B's wall clock of each run: training and the evaluation after it, one job.
  import wandb

  from vbrl.analysis.final_evaluation import ENTITY_PROJECT

  teacher = wandb.Api(timeout=120).run(f"{ENTITY_PROJECT}/{TEACHERS[task]}")
  rows = []
  for run, encoder, seed in [*runs, (teacher, "Teacher", "")]:
    config = run.config.get("train_cfg", run.config.get("agent", {}))
    rows.append(
      {
        "task": task,
        "variant": encoder,
        "run": run.id,
        "seed": seed,
        "runtime_h": float(run.summary.get("_runtime", float("nan"))) / 3600,
        "iterations": config.get("max_iterations", ""),
        "peak_vram_gb": peak_vram_gb(run),
        "created": run.created_at,
      }
    )
  return rows


def lift_cube_successes(trials: list[dict]) -> list[dict]:
  rows = []
  for trial in trials:
    if not trial["success"]:
      continue
    folder = REAL_RESULTS / "lift_cube" / trial["trial"]
    rows.append(
      {
        "variant": trial["variant"],
        "goal": trial["goal"],
        "start": trial["start"],
        "run_folder": str(folder),
        "final_distance_m": trial["final_distance_m"],
        "images": " ".join(
          str(folder / name)
          for name in ("end_external.png", "end_wrist.png")
          if (folder / name).is_file()
        ),
        "video": str(folder / "trace.npz"),
      }
    )
  return rows


def build(task: str, force: bool) -> list[Path]:
  outputs = {
    "curves": OUT / f"learning_curves_{task}.csv",
    "sim": OUT / f"sim_{task}.csv",
    "sweeps": OUT / f"color_sweeps_{task}.csv",
    "real": OUT / f"real_trials_{task}.csv",
    "time": OUT / f"training_time_{task}.csv",
  }
  written = []
  runs = None
  for name, path in outputs.items():
    if path.is_file() and not force:
      continue
    if name in ("curves", "sim", "time") and runs is None:
      runs = students(task)
    if name == "curves":
      rows = learning_curves(task, runs)
    elif name == "sim":
      rows = sim_values(task, runs)
    elif name == "sweeps":
      rows = colour_sweeps(task)
    elif name == "time":
      rows = training_time(task, runs)
    else:
      rows = real_trials(task)
      if rows and task == "lift_cube":
        written.append(
          write_csv(OUT / "lift_cube_real_successes.csv", lift_cube_successes(rows))
        )
    if rows:
      written.append(write_csv(path, rows))
  return written


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Behavior data of one task from W&B and the real-robot results."
  )
  parser.add_argument("--task", choices=sorted(CURVE_METRICS), action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or sorted(CURVE_METRICS):
    for path in build(task, args.force):
      print(path)


if __name__ == "__main__":
  main()


__all__ = ["OUT", "TEACHERS", "build", "deployed", "read_csv", "write_csv"]
