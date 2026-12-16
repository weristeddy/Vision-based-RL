from __future__ import annotations

import json
import math
from typing import Any

from vbrl.analysis.appendix.common import (
  CACHE,
  TASKS,
  latex_table,
  number,
  representative,
  run,
  task_name,
  write,
)
from vbrl.analysis.behavior import TEACHERS

DIMS = CACHE.parent / "observation_dims.json"
GROUPS = (("teacher", "T"), ("critic", "C"), ("actor", "S"))
DESCRIPTION = {
  "qpos": "joint positions",
  "qvel": "joint velocities",
  "target_qpos": "commanded joint targets",
  "tcp_pose": "gripper position and orientation",
  "goal_position": "goal position, gripper frame",
  "target_pose": "goal pose",
  "obj_pose": "object pose",
  "relative_yaw": "object-to-goal yaw",
  "object_to_goal": "object-to-goal vector",
  "ee_to_object": "gripper-to-object vector",
  "ee_to_cube": "gripper-to-cube vector",
  "cube_to_goal": "cube-to-goal vector",
  "chain_errors": "chain-to-goal errors",
  "link_overlaps": "overlap per link",
  "tcp_to_chain": "gripper-to-chain distance",
}
NOISE = r"\textsuperscript{\dag}"
GOAL_TERMS = ("target_pose", "goal_position")
CAMERAS = {"cam": "wrist camera", "external_cam": "external camera"}


def dims() -> dict:
  # Term dimensions of every group, read from the built student environment.
  if DIMS.is_file():
    return json.loads(DIMS.read_text())
  from vbrl.analysis.dataset import task_id
  from vbrl.analysis.pairs import env_for

  out = {}
  for task in TASKS:
    env = env_for(task_id(task, "DinoV2ViTS14-AfaFull6"), 1, 10.0)
    manager = env.observation_manager
    out[task] = {
      "groups": {
        g: [
          [n, list(d)]
          for n, d in zip(
            manager.active_terms[g], manager.group_obs_term_dim[g], strict=True
          )
        ]
        for g in manager.active_terms
      },
      "actions": env.action_manager.total_action_dim,
    }
    env.close()
  DIMS.parent.mkdir(parents=True, exist_ok=True)
  DIMS.write_text(json.dumps(out, indent=1))
  return out


def _scale(scale: Any) -> str:
  # A float, or one value per arm joint (the gripper's is absolute).
  values = set(scale.values()) if isinstance(scale, dict) else {scale}
  return ", ".join(number(v) for v in sorted(values))


def _size(shape: list[int]) -> str:
  return r"$\times$".join(map(str, shape)) if len(shape) > 1 else str(shape[0])


def build() -> list:
  found = dims()
  student = {
    t: representative(t, "DinoV2ViTS14-AfaFull6")["config"]["env_cfg"] for t in TASKS
  }
  teacher = {t: run(TEACHERS[t])["config"]["env_cfg"] for t in TASKS}
  notes = []
  for task in TASKS:
    names = [n for n, _ in found[task]["groups"]["teacher"]]
    logged = list(teacher[task]["observations"]["actor"]["terms"])
    if sorted(names) != sorted(logged):
      notes.append(
        f"% {task}: teacher group {names} differs from the teacher run's actor {logged}"
      )
  terms = list(
    dict.fromkeys(n for t in TASKS for g, _ in GROUPS for n, _ in found[t]["groups"][g])
  )
  noise = {}
  for task in TASKS:
    seen = {n for n, _ in found[task]["groups"]["actor"]} & set(GOAL_TERMS)
    for cfg in student[task]["commands"].values():
      shift = cfg.get("observation_position_noise", 0)
      turn = cfg.get("observation_yaw_noise", 0)
      if seen and (shift or turn):
        noise[task] = (shift, turn)
  rows = []
  for term in terms:
    row = [term.replace("_", r"\_"), DESCRIPTION.get(term, "")]
    for task in TASKS:
      for group, _ in GROUPS:
        shape = dict((n, d) for n, d in found[task]["groups"][group]).get(term)
        cell = "--" if shape is None else _size(shape)
        if (
          group == "actor"
          and shape is not None
          and term in GOAL_TERMS
          and task in noise
        ):
          cell += NOISE
        row.append(cell)
    rows.append(row)
  image = []
  for task in TASKS:
    camera = found[task]["groups"]["camera"]
    image += ["--", "--", _size(camera[0][1])]
  cameras = ", ".join(
    f"{CAMERAS[found[t]['groups']['camera'][0][0].removesuffix('_rgb')]} ({task_name(t)})"
    for t in TASKS
  )
  rows.append(["image", f"RGB, uint8: {cameras}", *image])
  totals = ["total (vector)", ""]
  for task in TASKS:
    for group, _ in GROUPS:
      totals.append(str(sum(math.prod(d) for _, d in found[task]["groups"][group])))
  rows.append(totals)
  header = ["Term", "Content"] + [
    f"{task_name(t)} {s}" if s == "T" else s for t in TASKS for _, s in GROUPS
  ]
  bias = "; ".join(
    f"{task_name(t)}: $\\pm${1000 * s:g} mm in x and y, $\\pm${math.degrees(y):.1f}$^\\circ$ in yaw"
    for t, (s, y) in noise.items()
  )
  caption = (
    "Observation terms and their dimensions per task, read from the built "
    "environments of the final configs: T, the teacher's actor (the state teacher, "
    "exact goal); C, the critic (teacher and student training); S, the student's "
    "proprioception, which the policy head receives with the image features. -- : not "
    "observed. Positions and orientations are in the arm's base frame unless the term says otherwise. No term "
    f"carries per-step noise. {NOISE}: a per-episode calibration bias of the goal "
    f"the student sees, drawn uniformly when the goal is drawn ({bias}). Chain "
    "Pushing's student gets no goal vector: the goal is the outline in its image."
  )
  text = latex_table(
    "ll" + "c" * 9, header, rows, caption, "tab:observations", rules=(len(rows) - 2,)
  )
  text += "\n".join(notes) + ("\n" if notes else "")
  text += "\n" + actions(found, student)
  return [write("table_observations", text)]


def actions(found: dict, student: dict) -> str:
  rows = []

  def add(label: str, get: Any) -> None:
    rows.append([label, *[get(t) for t in TASKS]])

  def act(task: str) -> dict:
    return student[task]["actions"]["joint_pos"]

  add("Dimension", lambda t: str(found[t]["actions"]))
  add(
    "Arm joints",
    lambda t: str(len([a for a in act(t)["actuator_names"] if a.startswith("joint")])),
  )
  add("Arm delta per step (rad, scaled action 1)", lambda t: _scale(act(t)["scale"]))
  add("Wrist-roll delta per step (rad)", lambda t: number(act(t)["wrist_roll_scale"]))
  add(
    "Gripper",
    lambda t: "absolute target" if act(t).get("absolute_names") else "fixed closed",
  )
  add("Command ramp (s)", lambda t: number(act(t)["ramp_s"]))
  add(
    "Control frequency (Hz)",
    lambda t: number(
      round(1 / (student[t]["sim"]["mujoco"]["timestep"] * student[t]["decimation"]))
    ),
  )
  caption = (
    "Action space per task, from the final configs. Each arm action is a "
    "target-relative joint delta: the scaled action is added to the previous joint "
    "target (not the measured position) and clipped to the soft joint limits; the "
    "policy output is clipped to $\\pm$1 first. The gripper of Cube Lifting takes an "
    "absolute target mapped from [-1, 1] onto its limits; in the pushing tasks it "
    "stays closed and is not an action. Command ramp: the linear ramp to each new "
    "target, as the arm's SDK commands it."
  )
  return latex_table(
    "lccc", ["Action", *[task_name(t) for t in TASKS]], rows, caption, "tab:actions"
  )


__all__ = ["build", "dims"]
