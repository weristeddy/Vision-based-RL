from __future__ import annotations

import math
from typing import Any

from vbrl.analysis.appendix.common import (
  TASKS,
  latex_table,
  number,
  representative,
  run,
  task_name,
  write,
)
from vbrl.analysis.behavior import TEACHERS

DEG = "$^\\circ$"
MODE = {"reset": "episode", "startup": "environment"}
# Event name -> (row label, category).
EVENTS = {
  "table_material": ("Table texture", "Visual"),
  "background": ("Background", "Visual"),
  "light_position": ("Light position", "Visual"),
  "light_direction": ("Light direction", "Visual"),
  "light_intensity": ("Light intensity, color, shadows", "Visual"),
  "object_color": ("Object color", "Visual"),
  "goal_color": ("Goal-marker color", "Visual"),
  "camera_position": ("Camera position", "Visual"),
  "camera_orientation": ("Camera orientation", "Visual"),
  "camera_fovy": ("Camera field of view", "Visual"),
  "fingertip_friction_slide": ("Fingertip friction, sliding", "Physics"),
  "fingertip_friction_spin": ("Fingertip friction, torsional", "Physics"),
  "fingertip_friction_roll": ("Fingertip friction, rolling", "Physics"),
  "object_friction": ("Object--table friction", "Physics"),
  "hinge_friction": ("Chain hinge friction", "Physics"),
  "hinge_damping": ("Chain hinge damping", "Physics"),
  "arm_joint_position_noise": ("Arm start pose", "Robot"),
}


def _interval(r: Any, unit: str = "", scale: float = 1.0, digits: int = 3) -> str:
  lo, hi = (scale * v for v in r)
  fmt = lambda v: number(float(f"{v:.{digits}g}"))  # noqa: E731
  if math.isclose(lo, -hi):
    return f"$\\pm${fmt(hi)}{unit}"
  return f"[{fmt(lo)}, {fmt(hi)}]{unit}"


def _axes(ranges: dict, unit: str = "", scale: float = 1.0) -> str:
  names = "xyz"
  return ", ".join(
    f"{names[int(k)]} {_interval(v, unit, scale)}" for k, v in ranges.items()
  )


def _rgb(ranges: Any) -> str:
  values = ranges.values() if isinstance(ranges, dict) else ranges
  return r" $\times$ ".join(_interval(v) for v in values)


def describe(name: str, event: dict) -> str:
  from vbrl.scenes.presets import AMBIENTCG_WOOD_FAMILIES, ambientcg_pool_paths

  p = event.get("params") or {}
  if name == "table_material":
    return f"one of {len(ambientcg_pool_paths(AMBIENTCG_WOOD_FAMILIES))} AmbientCG wood textures"
  if name == "background":
    return f"one of {p['count']} backgrounds"
  if name == "light_position":
    return _axes(p["ranges"], " m") + ", uniform"
  if name == "light_direction":
    return _axes(p["ranges"]) + ", uniform"
  if name == "light_intensity":
    return (
      f"diffuse {_interval(p['diffuse'])}, red--blue tilt {_interval(p['warmth'])}, "
      f"specular {_interval(p['specular'])}, ambient {_interval(p['ambient'])}; "
      f"shadows with probability {number(p['shadow_probability'])}"
    )
  if name in ("object_color", "goal_color"):
    return "RGB " + _rgb(p["ranges"]) + ", uniform"
  if name == "camera_position":
    return _axes(p["ranges"], " mm", 1000) + ", uniform, added"
  if name == "camera_orientation":
    return (
      ", ".join(
        f"{a} {_interval(p[f'{a}_range'], DEG, 180 / math.pi)}"
        for a in ("roll", "pitch", "yaw")
      )
      + ", uniform"
    )
  if name == "camera_fovy":
    return _interval(p["ranges"], "$^\\circ$") + ", added"
  if name.startswith("fingertip_friction"):
    return f"{_interval(p['ranges'])}, {p['distribution'].replace('_', '-')}"
  if name == "object_friction":
    return (
      f"Gaussian, mean {number(p['mean'])}, std {number(p['std'])}, "
      "at least 0, object and table alike"
    )
  if name in ("hinge_friction", "hinge_damping"):
    return f"$\\times${_interval(p['ranges'])}, {p['distribution'].replace('_', '-')}"
  if name == "arm_joint_position_noise":
    return f"home plus Gaussian joint offsets, std {number(p['position_std'])} rad"
  raise ValueError(f"No description for event {name}.")


def _task_rows(task: str, cfg: dict) -> dict[str, str]:
  # Delay, starts, goals and the goal-vector noise, from the logged config.
  out = {}
  actuators = cfg["scene"]["entities"]["robot"]["articulation"]["actuators"]
  step = cfg["sim"]["mujoco"]["timestep"]
  lags = {
    (a["delay_min_lag"], a["delay_max_lag"], a["delay_update_period"])
    for a in actuators
  }
  (low, high, period), *_ = lags
  out["Action delay"] = (
    f"{number(round(1000 * low * step))}--{number(round(1000 * high * step))} ms "
    f"({low}--{high} physics steps), redrawn every {period} steps"
  )
  (command,) = cfg["commands"].values()
  r = command["object_pose_range"]
  out["Object start"] = (
    f"x {_interval(r['x'], ' m')}, y {_interval(r['y'], ' m')}, "
    f"yaw {_interval(r['yaw'], DEG, 180 / math.pi)}"
  )
  if "hinge_range" in command:
    hinge = math.degrees(command["hinge_range"])
    out["Object start"] += f", hinges $\\pm${hinge:.0f}$^\\circ$, uniform"
    out["Goal"] = "as the start, drawn independently"
  elif task == "lift_cube":
    g = command["target_position_range"]
    out["Goal"] = ", ".join(f"{a} {_interval(g[a], ' m')}" for a in "xyz") + (
      f"; redrawn every {_interval(command['resampling_time_range'], ' s')}"
    )
  else:
    g = command["target_position_range"]
    out["Goal"] = (
      f"x {_interval(g['x'], ' m')}, y {_interval(g['y'], ' m')}, "
      f"yaw {_interval(command['target_yaw_range'], DEG, 180 / math.pi)}"
    )
  if command.get("near_object_start"):
    out["Arm start bank"] = (
      f"{1 + len(command['start_types'])} start types (home and "
      f"{len(command['start_types'])} near the object), weighted by recent success"
    )
  from vbrl.analysis.appendix.observations import GOAL_TERMS, dims

  seen = {n for n, _ in dims()[task]["groups"]["actor"]} & set(GOAL_TERMS)
  shift, turn = (
    command.get("observation_position_noise", 0),
    command.get("observation_yaw_noise", 0),
  )
  if seen and (shift or turn):
    out["Goal-vector noise"] = (
      f"$\\pm${1000 * shift:g} mm in x and y, $\\pm${math.degrees(turn):.1f}$^\\circ$ "
      "in yaw, uniform"
    )
  return out


EXTRA = {
  "Action delay": ("Robot", "policy step"),
  "Arm start bank": ("Robot", "episode"),
  "Object start": ("Task", "episode"),
  "Goal": ("Task", "episode"),
  "Goal-vector noise": ("Task", "episode"),
}


def build() -> list:
  student = {
    t: representative(t, "DinoV2ViTS14-AfaFull6")["config"]["env_cfg"] for t in TASKS
  }
  teacher = {t: run(TEACHERS[t])["config"]["env_cfg"] for t in TASKS}
  rows: dict[str, dict] = {}
  for task in TASKS:
    for name, event in student[task]["events"].items():
      if name not in EVENTS:
        continue
      label, category = EVENTS[name]
      row = rows.setdefault(
        label, {"category": category, "mode": set(), "cells": {}, "who": set()}
      )
      row["mode"].add(MODE[event["mode"]])
      row["cells"][task] = describe(name, event)
      row["who"].add("T+S" if name in teacher[task]["events"] else "S")
    for label, text in _task_rows(task, student[task]).items():
      category, mode = EXTRA[label]
      row = rows.setdefault(
        label, {"category": category, "mode": {mode}, "cells": {}, "who": set()}
      )
      row["cells"][task] = text
      teacher_text = _task_rows(task, teacher[task]).get(label)
      row["who"].add("T+S" if teacher_text == text else "S")
  order = ("Visual", "Physics", "Robot", "Task")
  table, rules = [], []
  for category in order:
    chosen = [(k, v) for k, v in rows.items() if v["category"] == category]
    if table:
      rules.append(len(table))
    for label, row in chosen:
      table.append(
        [
          label,
          "/".join(sorted(row["mode"])),
          "/".join(sorted(row["who"])),
          *[row["cells"].get(t, "--") for t in TASKS],
        ]
      )
  caption = (
    "Randomized factors in training, from the logged configs of the final runs "
    "(student and teacher). Drawn per: episode, at every reset; environment, once "
    "when the environment is built, fixed for the whole training. Policies: S, "
    "student training only (the teacher has no camera, so no visual randomization); "
    "T+S, teacher and student. Ranges are uniform unless stated; ``added'' shifts "
    "the calibrated value, $\\times$ scales the model's value. Light: the diffuse "
    "color is a gray level times (1 + t, 1, 1 - t) with the red--blue tilt t. "
    "Action delay: between the policy's command and the actuators, in 5 ms physics "
    "steps. Arm start bank: the pushing tasks start from home or from poses near the "
    "object, chosen by each start type's recent success. Goal-vector noise: a "
    "per-episode offset of the goal the student observes (the teacher sees the exact "
    "goal); Chain Pushing's student sees no goal vector."
  )
  text = latex_table(
    "lllp{3.6cm}p{3.6cm}p{3.6cm}",
    ["Factor", "Drawn per", "Policies", *[task_name(t) for t in TASKS]],
    table,
    caption,
    "tab:randomization",
    rules=tuple(rules),
  )
  return [write("table_randomization", text)]


__all__ = ["build", "describe"]
