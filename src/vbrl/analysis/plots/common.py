from __future__ import annotations

from pathlib import Path
from statistics import fmean, stdev

from vbrl.analysis.behavior import OUT, read_csv

# Lift-Cube's success is the real robot's: held and within 5 cm at the last step.
OUTCOME = {
  "lift_cube": "held_at_goal",
  "push_t": "overlap",
  "push_chain": "chain_overlap",
}
SUCCESS = {
  "lift_cube": "held_at_goal",
  "push_t": "final_success",
  "push_chain": "chain_final_success",
}
OUTCOME_LABEL = {
  "lift_cube": "Success rate (%)",
  "push_t": "Final overlap (%)",
  "push_chain": "Final overlap (%)",
}
HELD_OUT = {
  "lift_cube": (
    "real_table",
    "marble019",
    "ood_light",
    "object_color_sweep",
    "colour_swap",
  ),
  "push_t": (
    "real_table",
    "marble019",
    "ood_light",
    "object_color_sweep",
    "goal_color_sweep",
    "colour_swap",
  ),
  "push_chain": (
    "real_table",
    "marble019",
    "ood_light",
    "object_color_sweep",
    "goal_color_sweep",
    "colour_swap",
  ),
}
INVALID: set[tuple[str, str]] = set()
SCENE_LABELS = {
  "training": "Training",
  "wood049": "Reference",
  "real_table": "Real table",
  "marble019": "Marble",
  "ood_light": "Light",
  "object_color_sweep": "Object color",
  "goal_color_sweep": "Goal color",
  "colour_swap": "Color swap",
}
# Lift-Cube's goal is never in view, so its swap only turns the cube green.
TASK_SCENE_LABELS = {("lift_cube", "colour_swap"): "Cube green"}


def scene_label(task: str, scene: str) -> str:
  return TASK_SCENE_LABELS.get((task, scene), SCENE_LABELS[scene])


def _rows(name: str, task: str) -> list[dict]:
  path = OUT / f"{name}_{task}.csv"
  return read_csv(path) if path.is_file() else []


def sim(task: str) -> list[dict]:
  return _rows("sim", task)


def real(task: str) -> list[dict]:
  return _rows("real_trials", task)


def sweeps(task: str) -> list[dict]:
  return _rows("color_sweeps", task)


def seeds(rows: list[dict], variant: str, scene: str, metric: str) -> list[float]:
  if rows and (rows[0]["task"], scene) in INVALID:
    return []
  return [
    float(r["value"])
    for r in rows
    if (r["variant"], r["scene"], r["metric"]) == (variant, scene, metric)
  ]


def mean_std(values: list[float]) -> tuple[float, float]:
  if not values:
    return float("nan"), float("nan")
  return fmean(values), stdev(values) if len(values) > 1 else 0.0


def output(folder: str, name: str) -> Path:
  return OUT.parent / folder / name


def signed(value: float, digits: int = 0) -> str:
  text = f"{value:+.{digits}f}"
  if float(text) == 0:
    text = f"{0:.{digits}f}"
  return "$" + text.replace("-", "{-}") + "$"


__all__ = [
  "HELD_OUT",
  "INVALID",
  "OUTCOME",
  "OUTCOME_LABEL",
  "SUCCESS",
  "mean_std",
  "output",
  "real",
  "scene_label",
  "seeds",
  "signed",
  "sim",
  "sweeps",
]
