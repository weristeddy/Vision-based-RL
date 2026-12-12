from __future__ import annotations

import argparse
import json
from datetime import date
from functools import cache
from typing import Any

import numpy as np

from vbrl.analysis.dataset import (
  MIN_PIXELS,
  RENDER_VARIANT,
  TRAINING,
  _commit,
  folder,
  real_trial_seconds,
  render_set,
  task_id,
)
from vbrl.analysis.pairs import (
  HOME_SLACK_M,
  OBJECT,
  States,
  _cube_rest_height,
  gripper_centres,
  home_gripper,
  read_states,
  rollout_states,
  within_home,
)
from vbrl.analysis.plot_style import ANALYSIS, TASKS, VARIANTS

STATES = 50_000
EVERY = 5
CONTROL_HZ = 20
# Cube Lifting: only states with the gripper center farther than this from the cube.
REACH_M = 0.03
# Beyond the outermost real object and goal.
MARGIN_M = 0.02
# The push tasks' object spawn range; the cube is spread over it too.
WORKSPACE = ((0.2, 0.5), (-0.2, 0.2))
POOL = 400_000
CANDIDATES = 2
SAMPLER_ENVS = 1024
SEED = 0
EPISODE_STRIDE = 1_000_000


def _concat(parts: list[States]) -> States:
  return States(
    *(
      np.concatenate([getattr(p, f) for p in parts])
      for f in ("joints", "objects", "goals")
    )
  )


def _kept(task: str, states: States, ee: Any) -> Any:
  # The real frames' rule: the arm between home and the object; Cube Lifting also
  # only before the gripper is within REACH_M of the cube.
  keep = within_home(states.objects, ee)
  if task == "lift_cube":
    keep &= np.linalg.norm(ee - np.asarray(states.objects)[:, :3], axis=1) > REACH_M
  return keep


def _span(points: Any) -> tuple:
  points = np.asarray(points, dtype=float)
  return tuple(
    (float(points[:, i].min() - MARGIN_M), float(points[:, i].max() + MARGIN_M))
    for i in range(points.shape[1])
  )


@cache
def real_ranges(task: str) -> dict[str, tuple]:
  # Every real object position (each reliably fitted frame; Cube Lifting the cube's
  # start) and goal, plus MARGIN_M.
  from vbrl.analysis.control import configurations

  configs = configurations(task)
  goals = np.array([c["target"] for c in configs])
  if task == "lift_cube":
    objects = np.array([c["object"][:2] for c in configs])
  else:
    from vbrl.analysis.feature_analysis import _read
    from vbrl.analysis.real_fits import path

    fits = [r for r in _read(path(task)) if r["reliable"] == "True"]
    objects = np.array([[float(r["x"]), float(r["y"])] for r in fits])
  if task == "push_chain":
    objects = np.concatenate([objects, goals[:, :2]])
  return {
    "object": _span(objects),
    "goal": _span(goals[:, : 3 if task == "lift_cube" else 2]),
  }


def _union(a: tuple, b: tuple) -> tuple:
  return (min(a[0], b[0]), max(a[1], b[1]))


def _visible(task: str, states: States, need: int, rng: Any) -> Any:
  # The object in view (at least MIN_PIXELS), as for the real frames; need of them
  # at random, with their training-distribution renders on the rig geometry.
  order = rng.permutation(len(states))[: CANDIDATES * need]
  rendered = render_set(
    task, TRAINING, states.take(order), masks=("object_masks",), rig=True
  )
  pixels = rendered.pop("object_masks").reshape(len(order), -1).sum(1)
  seen = np.flatnonzero(pixels >= MIN_PIXELS)[:need]
  return order[seen], rendered["obs_camera"][seen]


def rollout_half(task: str, students: dict[str, str], count: int) -> tuple:
  # Every student an equal share, from its own episodes of the real trials' length
  # in the training distribution, every EVERY-th step.
  share = count // len(students)
  seconds = real_trial_seconds(task)
  frames = round(seconds * CONTROL_HZ) // EVERY
  parts, images, extras = [], [], []
  for k, (variant, run) in enumerate(students.items()):
    episodes = -(-CANDIDATES * share // frames)
    while True:
      reach = REACH_M if task == "lift_cube" else None
      states, extra = rollout_states(
        task_id(task, variant), run, episodes, EVERY, seconds, reach
      )
      far = np.flatnonzero(_kept(task, states, extra["ee_site"]))
      if len(far) >= CANDIDATES * share:
        break
      episodes = int(episodes * 1.3 * CANDIDATES * share / max(len(far), 1)) + 1
    states, extra = states.take(far), {key: v[far] for key, v in extra.items()}
    chosen, pixels = _visible(task, states, share, np.random.default_rng(SEED + k))
    if len(chosen) < share:
      raise RuntimeError(f"{variant}: {len(chosen)} in view, {share} needed.")
    extra = {key: v[chosen] for key, v in extra.items()}
    extra["episode"] = extra["episode"] + k * EPISODE_STRIDE
    extra["variant"] = np.full(share, variant)
    parts.append(states.take(chosen))
    images.append(pixels)
    extras.append(extra)
    print(f"{task} {variant}: {share} rollout states", flush=True)
  extra = {key: np.concatenate([e[key] for e in extras]) for key in extras[0]}
  return _concat(parts), np.concatenate(images), extra


def _sampler(task: str) -> Any:
  from dataclasses import replace

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import vbrl.tasks  # noqa: F401

  cfg = load_env_cfg(task_id(task, RENDER_VARIANT), play=True)
  cfg.scene.num_envs, cfg.seed = SAMPLER_ENVS, SEED
  command = next(iter(cfg.commands.values()))
  real = real_ranges(task)
  r = command.object_pose_range
  x, y = (WORKSPACE[0], WORKSPACE[1]) if task == "lift_cube" else (r.x, r.y)
  command.object_pose_range = replace(
    r, x=_union(x, real["object"][0]), y=_union(y, real["object"][1])
  )
  if task != "push_chain":
    t = command.target_position_range
    axes = ("x", "y", "z")[: len(real["goal"])]
    command.target_position_range = replace(
      t, **{a: _union(getattr(t, a), real["goal"][i]) for i, a in enumerate(axes)}
    )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  return env


class Arm:
  # Arm poses drawn uniformly over the soft joint limits, kept when the gripper
  # center is no farther from the object, in the table plane, than at home, and the
  # robot touches nothing else (the closed fingers touch each other).
  def __init__(self, env: Any, task: str, rng: Any) -> None:
    import mujoco
    from scipy.spatial import cKDTree

    model = env.sim.mj_model
    self.model, self.data, self.task, self.rng = model, mujoco.MjData(model), task, rng
    robot = env.scene["robot"]
    limits = robot.data.soft_joint_pos_limits[0].cpu().numpy()
    self.default = robot.data.default_joint_pos[0].cpu().numpy()
    self.limits = limits
    names = [model.joint(i).name for i in range(model.njnt)]
    self.arm = np.array(
      [model.jnt_qposadr[names.index(f"robot/joint_{i}")] for i in range(6)]
    )
    self.robot_q = np.array(
      [model.jnt_qposadr[i] for i, n in enumerate(names) if n.startswith("robot/")]
    )
    self.free = model.jnt_qposadr[
      names.index(next(n for n in names if n.startswith(f"{OBJECT[task]}/")))
    ]
    self.site = model.site("robot/ee_site").id
    bodies = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
    self.robot_geom = np.array([b.startswith("robot/") for b in bodies])
    self.data.qpos[:] = model.qpos0
    self.pool = rng.uniform(limits[:6, 0], limits[:6, 1], (POOL, 6))
    ends = np.empty((POOL, 3))
    for i, q in enumerate(self.pool):
      self.data.qpos[self.arm] = q
      mujoco.mj_kinematics(model, self.data)
      ends[i] = self.data.site_xpos[self.site]
    self.tree = cKDTree(ends[:, :2])
    self.ends = ends
    self.home = home_gripper()

  def joints(self) -> Any:
    q = self.default.copy()
    if self.task == "lift_cube":
      q[6:] = self.rng.uniform(*self.limits[6])
    return q

  def place(self, qpos: Any, origin: Any) -> tuple[Any, Any] | None:
    import mujoco

    data = self.data
    data.qpos[:] = qpos
    data.qpos[self.free : self.free + 3] -= origin
    centre = data.qpos[self.free : self.free + 3].copy()
    reach = np.linalg.norm(self.home[:2] - centre[:2]) + HOME_SLACK_M
    near = np.array(self.tree.query_ball_point(centre[:2], reach), dtype=int)
    for i in self.rng.permutation(near):
      if self.task == "lift_cube" and np.linalg.norm(self.ends[i] - centre) <= REACH_M:
        continue
      joints = self.joints()
      joints[:6] = self.pool[i]
      data.qpos[self.robot_q] = joints
      mujoco.mj_kinematics(self.model, data)
      mujoco.mj_collision(self.model, data)
      robot = self.robot_geom[data.contact.geom[: data.ncon]]
      if not (robot[:, 0] ^ robot[:, 1]).any():
        return joints, data.site_xpos[self.site].copy()
    return None


def _draw(env: Any, task: str, arm: Arm, count: int) -> tuple[States, Any]:
  # Object and goal from the task's own draw (the cube spread over WORKSPACE and set
  # down on the table), the arm from Arm.
  import torch

  command = env.command_manager.get_term(env.command_manager.active_terms[0])
  ids = torch.arange(env.num_envs, device=env.device)
  origins = env.scene.env_origins.cpu().numpy()
  parts, ends = [], []
  while sum(len(p) for p in parts) < count:
    command._resample_command(ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    drawn = read_states(env, task)
    qpos = env.sim.data.qpos.cpu().numpy()
    if task == "lift_cube":
      qpos[:, arm.free + 2] = origins[:, 2] + _cube_rest_height()
    found = {k: arm.place(qpos[k], origins[k]) for k in range(env.num_envs)}
    keep = [k for k, f in found.items() if f is not None]
    drawn = drawn.take(np.array(keep))
    drawn.joints = np.array([found[k][0] for k in keep], dtype=np.float32)
    if task == "lift_cube":
      drawn.objects[:, 2] = _cube_rest_height()
    parts.append(drawn)
    ends += [found[k][1] for k in keep]
  return _concat(parts).take(np.arange(count)), np.array(ends[:count])


def uniform_half(task: str, count: int) -> tuple:
  rng = np.random.default_rng(SEED)
  env = _sampler(task)
  arm = Arm(env, task, rng)
  parts, images, ends = [], [], []
  while (have := sum(len(p) for p in parts)) < count:
    states, end = _draw(env, task, arm, CANDIDATES * (count - have))
    chosen, pixels = _visible(task, states, count - have, rng)
    parts.append(states.take(chosen))
    images.append(pixels)
    ends.append(end[chosen])
  env.close()
  extra = {
    "episode": len(VARIANTS) * EPISODE_STRIDE + np.arange(count),
    "step": np.full(count, -1),
    "ee_site": np.concatenate(ends),
    "variant": np.full(count, "uniform"),
  }
  print(f"{task}: {count} uniform states", flush=True)
  return _concat(parts), np.concatenate(images), extra


def build(task: str, students: dict[str, str], count: int, force: bool) -> None:
  out = folder(task)
  states_file, images_file = out / "states.npz", out / "train.npz"
  if not force and states_file.is_file() and images_file.is_file():
    return
  halves = [rollout_half(task, students, count // 2), uniform_half(task, count // 2)]
  states = _concat([h[0] for h in halves])
  extra = {key: np.concatenate([h[2][key] for h in halves]) for key in halves[0][2]}
  extra["source"] = np.array(
    ["rollout"] * len(halves[0][0]) + ["uniform"] * len(halves[1][0])
  )
  check = gripper_centres(states.joints)[0] - extra["ee_site"]
  np.savez_compressed(
    states_file,
    joints=states.joints,
    objects=states.objects,
    goals=states.goals,
    kinematics_error_m=np.linalg.norm(check, axis=1),
    **extra,
  )
  np.savez_compressed(
    images_file,
    obs_camera=np.concatenate([h[1] for h in halves]),
    geometry="rig",
  )
  manifest(task, students)


def manifest(task: str, students: dict) -> None:
  from vbrl.analysis.behavior import deployed

  data = np.load(folder(task) / "states.npz")
  real = np.load(folder(task) / "real.npz")
  path = ANALYSIS / task / "manifest.json"
  path.write_text(
    json.dumps(
      {
        "task": task,
        "states": int(len(data["joints"])),
        "states_per_source": {
          v: int((data["variant"] == v).sum()) for v in [*students, "uniform"]
        },
        "rollout": {
          "students": students,
          "config": "play, training distribution",
          "scene": TRAINING,
          "every_nth_step": EVERY,
          "episode_s": real_trial_seconds(task),
        },
        "uniform": {
          "object_and_goal": "the task's own draw over the training range and "
          f"every real position plus {MARGIN_M} m: {real_ranges(task)}",
          "arm": "uniform joints within the soft limits, gripper center no "
          "farther from the object (table plane) than at home, no robot contact",
        },
        "lift_reach_cut_m": REACH_M if task == "lift_cube" else None,
        "render": {"scene": TRAINING, "geometry": "rig"},
        "real_pairs": int(len(real["trial"])),
        "kinematics_check_max_error_mm": float(1000 * data["kinematics_error_m"].max()),
        "deployed_seeds": deployed(task),
        "commit": _commit(),
        "date": date.today().isoformat(),
      },
      indent=2,
    )
    + "\n"
  )


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import deployed

  parser = argparse.ArgumentParser(description="The probes' training and test states.")
  parser.add_argument("--task", required=True, choices=TASKS)
  parser.add_argument("--states", type=int, default=STATES)
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  students = {v: r for v, r in deployed(args.task).items() if not VARIANTS[v].appendix}
  build(args.task, students, args.states, args.force)
  print(folder(args.task))


if __name__ == "__main__":
  main()


__all__ = ["Arm", "build", "uniform_half"]
