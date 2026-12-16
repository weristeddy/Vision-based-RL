from __future__ import annotations

import json
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.appendix.common import CACHE, OUT, TASKS, representative, task_name
from vbrl.analysis.behavior import write_csv

POSE = ("x", "y", "yaw", "hinge_1", "hinge_2")
START_COLOR, GOAL_COLOR, RANGE_COLOR = "#2a78d6", "#eb6834", "#9a9a9a"


def configurations(task: str) -> list[dict]:
  # The measured start and goal of every real trial (control.configurations, the
  # control experiment's source), cached.
  path = CACHE.parent / f"layout_{task}.json"
  if not path.is_file():
    from vbrl.analysis.control import configurations as measured

    rows = [
      {
        "trial": c["trial"],
        "goal": c["goal"],
        "object": [float(v) for v in c["object"]],
        "target": [float(v) for v in c["target"]],
      }
      for c in measured(task)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
  return json.loads(path.read_text())


def representatives(configs: list[dict]) -> list[dict]:
  # One start per template position (goal, run): the trial nearest its mean x, y.
  groups: dict[tuple, list] = {}
  for c in configs:
    groups.setdefault((c["goal"], c["trial"].rsplit("run", 1)[1]), []).append(c)
  out = []
  for group in groups.values():
    xy = np.array([c["object"][:2] for c in group])
    out.append(group[int(np.argmin(np.linalg.norm(xy - xy.mean(0), axis=1)))])
  return out


def outline(task: str, pose: Any) -> list[Any]:
  # The object's collision geoms in the table plane, as rig.measure renders them.
  from vbrl.rig.measure import _CIRCLE, _rectangle, bodies, object_xml, parts

  placed = bodies(task, pose)
  shapes = []
  for link, kind, centre, extent, _, _ in parts(object_xml(task)):
    local = (
      _rectangle(centre, extent) if kind == "box" else centre + extent[0] * _CIRCLE
    )
    x, y, yaw = placed[link][:3]
    c, s = np.cos(yaw), np.sin(yaw)
    shapes.append(local @ np.array([[c, s], [-s, c]]) + (x, y))
  return shapes


def ranges(task: str) -> dict[str, tuple]:
  cfg = representative(task, "DinoV2ViTS14-AfaFull6")["config"]["env_cfg"]
  (command,) = cfg["commands"].values()
  start = command["object_pose_range"]
  out = {"start": (start["x"], start["y"])}
  if task == "push_chain":
    out["goal"] = out["start"]
  else:
    goal = command["target_position_range"]
    out["goal"] = (goal["x"], goal["y"])
  return out


def plot() -> Any:
  from matplotlib.colors import to_rgba
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch, Polygon, Rectangle

  plt = style.setup()
  figure, axes = plt.subplots(
    1, len(TASKS), figsize=(style.FULL_WIDTH, 7.2 * style.CM), layout="constrained"
  )
  table = []
  for axis, letter, task in zip(axes, "abc", TASKS, strict=True):
    configs = configurations(task)
    spans = ranges(task)
    same = spans["start"] == spans["goal"]
    for name, (xs, ys) in spans.items():
      if name == "goal" and same:
        continue
      axis.add_patch(
        Rectangle(
          (ys[0], xs[0]),
          ys[1] - ys[0],
          xs[1] - xs[0],
          facecolor=to_rgba(RANGE_COLOR, 0.18 if name == "start" else 0.0),
          edgecolor=RANGE_COLOR,
          lw=0.8,
          ls="-" if name == "start" else (0, (3, 2)),
        )
      )
    for c in representatives(configs):
      for shape in outline(task, c["object"]):
        axis.add_patch(
          Polygon(shape[:, ::-1], closed=True, fill=False, ec=START_COLOR, lw=0.8)
        )
    for c in configs:
      table.append(
        {
          "task": task,
          "trial": c["trial"],
          "kind": "start",
          **dict(zip(POSE, c["object"], strict=False)),
        }
      )
    goals = {c["goal"]: c["target"] for c in configs}
    for number, goal in sorted(goals.items()):
      if task == "lift_cube":
        axis.plot(goal[1], goal[0], marker="*", ms=7, color=GOAL_COLOR, mec="none")
        label = f"{number}: z {goal[2]:.2f} m"
        axis.annotate(
          label,
          (goal[1], goal[0]),
          xytext=(4, 3),
          textcoords="offset points",
          fontsize=style.TICK_SIZE - 1,
        )
      else:
        for shape in outline(task, goal):
          axis.add_patch(
            Polygon(shape[:, ::-1], closed=True, fill=False, ec=GOAL_COLOR, lw=1.1)
          )
        centre = np.mean(np.concatenate(outline(task, goal)), axis=0)
        axis.annotate(
          str(number),
          (centre[1], centre[0]),
          ha="center",
          va="center",
          fontsize=style.TICK_SIZE - 1,
          color=GOAL_COLOR,
        )
      table.append(
        {
          "task": task,
          "trial": f"goal{number}",
          "kind": "goal",
          **dict(zip("xyz" if task == "lift_cube" else POSE, goal, strict=False)),
        }
      )
    axis.plot(0.0, 0.0, marker="s", ms=6, color=style.INK)
    axis.annotate(
      "robot base",
      (0.0, 0.0),
      xytext=(0, 5),
      textcoords="offset points",
      ha="center",
      fontsize=style.TICK_SIZE - 1,
    )
    axis.set_aspect("equal")
    axis.set_xlim(0.3, -0.3)
    axis.set_ylim(-0.05, 0.62)
    axis.set_xlabel("y (m)")
    if axis is axes[0]:
      axis.set_ylabel("x (m)")
    style.panel_label(axis, letter, task_name(task))
    style.clean_axes(axis)
  handles = [
    Line2D([], [], color=START_COLOR, lw=0.8, label="Real starts (one per position)"),
    Line2D([], [], color=GOAL_COLOR, lw=1.2, label="Goals (Cube Lifting: x, y)"),
    Patch(
      facecolor=RANGE_COLOR, alpha=0.18, edgecolor=RANGE_COLOR, label="Training starts"
    ),
    Line2D(
      [],
      [],
      color=RANGE_COLOR,
      lw=0.8,
      ls=(0, (3, 2)),
      label="Training goals (if different)",
    ),
  ]
  figure.legend(handles=handles, loc="outside upper center", ncol=4)
  write_csv(OUT / "fig_real_layout.csv", table)
  return style.save(figure, OUT / "fig_real_layout.pdf")


def build() -> list:
  return [plot()]


__all__ = ["build", "configurations", "outline"]
