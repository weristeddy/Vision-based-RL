from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EXPOSURE_MS = 8.0
PROJECT = "eduard-nicolae-robot-learning/mjlab"
OBJECT = {"lift_cube": "cube", "push_t": "object", "push_chain": "object"}
# The camera each task's policy sees, as configs/deployment/rig.yaml names it.
CAMERA_SERIALS = {
  "push_t": "260322270027",
  "push_chain": "260322270027",
  "lift_cube": "412622271761",
}
CAMERA_DR = ("camera_position", "camera_orientation", "camera_fovy")
LOAD_ATTEMPTS = 6
LOAD_WAIT_S = 120
# The arm at home must pass the home rule: the recorded start pose is a few mm off.
HOME_SLACK_M = 0.01


@dataclass
class States:
  joints: Any
  objects: Any
  goals: Any

  def __len__(self) -> int:
    return len(self.joints)

  def take(self, index: Any) -> States:
    return States(self.joints[index], self.objects[index], self.goals[index])

  def save(self, path: Path) -> None:
    np.savez_compressed(
      path, joints=self.joints, objects=self.objects, goals=self.goals
    )

  @classmethod
  def load(cls, path: Path) -> States:
    data = np.load(path)
    return cls(data["joints"], data["objects"], data["goals"])


def task_of(task_id: str) -> str:
  return next(
    t
    for t, n in (
      ("lift_cube", "LiftCube"),
      ("push_t", "PushT"),
      ("push_chain", "PushChain"),
    )
    if n in task_id
  )


def frame_joints(trace: Any, exposure_ms: float = EXPOSURE_MS) -> Any:
  read = trace["time"] - trace["compute_ms"] / 1000.0
  shot = read - (trace["camera_age_ms"] + exposure_ms / 2.0) / 1000.0
  joints = trace["joint_pos"]
  return np.stack(
    [np.interp(shot, read, joints[:, j]) for j in range(joints.shape[1])], -1
  )


def sim_joints(real: Any) -> Any:
  return np.concatenate([real[:, :7], real[:, 6:7]], axis=1)


def _exposure_ms(episode: dict, camera: str) -> float:
  settings = episode.get("cameras", {}).get(camera, {})
  return settings.get("camera_exposure_us", EXPOSURE_MS * 1000.0) / 1000.0


def _measure(image: Any, task: str) -> Any:
  from vbrl.rig.measure import measure_object, view_for

  return measure_object(view_for(image), image, task)


def real_frames(
  run: Path, every: int = 1, pool: Any = None, fits: Any = None
) -> tuple[Any, States, Any]:
  episode = json.loads((run / "episode.json").read_text())
  task, camera = episode["task"], episode.get("camera", episode.get("encoder_camera"))
  trace = np.load(run / "trace.npz")
  steps = np.arange(0, len(trace["time"]), every)
  images = trace[f"{camera}_frames"][steps]
  external = trace["external_frames"][steps]
  tasks = [task] * len(external)
  if fits is None:
    fits = list(
      pool.map(_measure, external, tasks) if pool else map(_measure, external, tasks)
    )
  objects = np.array([fit.pose for fit in fits])
  goal = np.asarray(episode["goal"], dtype=float)
  joints = frame_joints(trace, _exposure_ms(episode, camera))
  states = States(
    sim_joints(joints[steps]),
    objects,
    np.repeat(goal[None], len(steps), 0),
  )
  return images, states, np.array([fit.reliable for fit in fits])


def home_gripper() -> Any:
  from vbrl.asset_zoo.robots.trossen_wxai.wxai_constants import _HOME_JOINT_POS

  return gripper_centres(np.array([list(_HOME_JOINT_POS.values())]))[0][0]


def within_home(objects: Any, gripper: Any) -> Any:
  # The arm between home and the object: the gripper center no farther from the
  # object, in the table plane, than at the home pose.
  xy = np.asarray(objects, dtype=float)[:, :2]
  near = np.linalg.norm(np.asarray(gripper)[:, :2] - xy, axis=1)
  return near <= np.linalg.norm(home_gripper()[:2] - xy, axis=1) + HOME_SLACK_M


def gripper_centres(joints: Any) -> tuple[Any, Any]:
  from vbrl.deployment.config import TABLE_Z_BASE_M
  from vbrl.deployment.kinematics import Kinematics

  kinematics = Kinematics()
  poses = [kinematics.ee_pose(q) for q in np.asarray(joints, dtype=float)]
  # Kinematics is in the arm's base frame; env origins sit on the table top.
  positions = np.array([p for p, _ in poses]) - np.array([0.0, 0.0, TABLE_Z_BASE_M])
  rotations = np.array([_rotation(q) for _, q in poses])
  return positions, rotations


def _rotation(quaternion: Any) -> Any:
  import mujoco

  matrix = np.empty(9)
  mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=float))
  return matrix.reshape(3, 3)


def cube_in_gripper(joints: Any, cubes: Any) -> Any:
  positions, rotations = gripper_centres(joints)
  return np.einsum("nji,nj->ni", rotations, np.asarray(cubes)[:, :3] - positions)


def real_lift_frames(
  run: Path, every: int, reach_m: float
) -> tuple[Any, States, Any, dict]:
  from vbrl.rig.measure import measure_object, read, view_for

  episode = json.loads((run / "episode.json").read_text())
  camera = episode["camera"]
  trace = np.load(run / "trace.npz")
  start = read(run / "start_external.png")
  fit = measure_object(view_for(start), start, "lift_cube")
  joints = sim_joints(frame_joints(trace, _exposure_ms(episode, camera)))
  height = _cube_rest_height() + table_height(np.array([fit.pose[:2]]))[0]
  cube = np.array([fit.pose[0], fit.pose[1], height])
  distance = np.linalg.norm(gripper_centres(joints)[0] - cube, axis=1)
  near = np.flatnonzero(distance < reach_m)
  cut = int(near[0]) if len(near) else len(joints)
  steps = np.arange(0, cut, every)
  objects = np.tile(np.asarray(fit.pose[:3]), (len(steps), 1))
  goal = np.asarray(episode["goal"], dtype=float)
  states = States(joints[steps], objects, np.repeat(goal[None], len(steps), 0))
  info = {
    "steps": len(joints),
    "cut_step": cut,
    "frames": len(steps),
    "start_fit_iou": fit.iou,
    "start_fit_reliable": fit.reliable,
  }
  return trace[f"{camera}_frames"][steps], states, steps, info


def _cube_rest_height() -> float:
  from vbrl.rig.measure import object_xml, parts

  return max(p[5] for p in parts(object_xml("lift_cube"))) / 2


def real_intrinsics(serial: str, size: int = 224) -> tuple[float, ...]:
  from vbrl.paths import checkout_root
  from vbrl.rig.view import INTRINSICS

  cameras = json.loads((checkout_root() / INTRINSICS).read_text())
  native = next(c for c in cameras if c["serial"] == serial)["modes"]["424x240"]
  native = native["native"]
  # The deployed camera centre-crops 424 x 240 to size x size.
  left, top = (native["width"] - size) // 2, (native["height"] - size) // 2
  return native["fx"], native["fy"], native["cx"] - left, native["cy"] - top


def _real_camera(spec_fn: Any, camera: str, serial: str, size: int) -> Any:
  fx, fy, u0, v0 = real_intrinsics(serial, size)
  # mujoco_warp reads the principal point as an offset from the sensor centre.
  unit = 1e-3

  def build() -> Any:
    spec = spec_fn()
    cam = spec.camera(camera)
    cam.resolution = [size, size]
    cam.sensor_size = [size * unit, size * unit]
    cam.focal_length = [fx * unit, fy * unit]
    cam.principal_length = [(size / 2 - u0) * unit, (size / 2 - v0) * unit]
    return spec

  return build


def make_env(
  task_id: str,
  scene: str,
  num_envs: int,
  segmentation: bool = False,
  rig: bool = False,
  fixed_appearance: bool = False,
  modify: Any = None,
) -> Any:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import vbrl.tasks  # noqa: F401
  from vbrl.scenes.builder import replace_scene

  cfg = replace_scene(load_env_cfg(task_id, play=True), scene=scene)
  cfg.scene.num_envs, cfg.seed = num_envs, 0
  for name in CAMERA_DR:
    cfg.events.pop(name, None)
  if fixed_appearance:
    from vbrl.scenes.builder import SCENE_EVENTS
    from vbrl.scenes.presets import GOAL_COLOUR_EVENT

    for name in list(cfg.events):
      if name in (*SCENE_EVENTS, GOAL_COLOUR_EVENT) or any(
        word in name for word in ("light", "colour", "color")
      ):
        cfg.events.pop(name)
  camera = next(s for s in cfg.scene.sensors if hasattr(s, "data_types"))
  if segmentation:
    camera.data_types = ("rgb", "segmentation")
  if rig:
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = _real_camera(
      robot.spec_fn,
      camera.camera_name.removeprefix("robot/"),
      CAMERA_SERIALS[task_of(task_id)],
      camera.width,
    )
  if modify is not None:
    modify(cfg)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.seed(0)
  env.reset()
  return env


def _yaw_quat(yaw: Any) -> Any:
  import torch
  from mjlab.utils.lab_api.math import quat_from_euler_xyz

  zero = torch.zeros_like(yaw)
  return quat_from_euler_xyz(zero, zero, yaw)


def table_plane() -> tuple[float, float, float]:
  from vbrl.deployment.config import TABLE_Z_BASE_M
  from vbrl.paths import checkout_root
  from vbrl.rig.view import EXTRINSICS

  c, a, b = json.loads((checkout_root() / EXTRINSICS).read_text())["table_plane"][
    "c_a_b"
  ]
  # z = c + a x + b y in the arm's base frame; env origins sit on the sim table top.
  return c - TABLE_Z_BASE_M, a, b


def table_height(xy: Any) -> Any:
  c, a, b = table_plane()
  xy = np.asarray(xy, dtype=float)
  return c + a * xy[:, 0] + b * xy[:, 1]


def on_rig_table(objects: Any) -> Any:
  # Rollout poses rest on the flat sim table; on the calibrated plane a resting cube
  # would sink up to ~1 cm, so lift it onto the plane. A held cube keeps its pose.
  objects = np.array(objects, dtype=float)
  floor = table_height(objects[:, :2]) + _cube_rest_height()
  objects[:, 2] = np.maximum(objects[:, 2], floor)
  return objects


def _tilt(n: int, device: Any) -> Any:
  import math

  import torch

  _, a, b = table_plane()
  norm = math.sqrt(a * a + b * b + 1.0)
  angle = math.acos(1.0 / norm)
  axis = torch.tensor([b, -a, 0.0], device=device)
  axis = axis / axis.norm()
  quat = torch.cat(
    (torch.tensor([math.cos(angle / 2)], device=device), math.sin(angle / 2) * axis)
  )
  return quat.expand(n, 4)


def _on_table(origins: Any, xy: Any, height: float, yaw: Any, rig: bool) -> Any:
  import torch
  from mjlab.utils.lab_api.math import quat_mul

  z = torch.full_like(xy[:, :1], height)
  quat = _yaw_quat(yaw)
  if rig:
    c, a, b = table_plane()
    z = z + c + a * xy[:, :1] + b * xy[:, 1:2]
    quat = quat_mul(_tilt(len(xy), xy.device), quat)
  return torch.cat((origins[:, :2] + xy, origins[:, 2:3] + z, quat), -1)


def set_states(env: Any, task: str, states: States, rig: bool = False) -> None:
  import torch

  if rig and np.asarray(states.objects).shape[1] == 7:
    states = States(states.joints, on_rig_table(states.objects), states.goals)
  device, n = env.device, len(states)
  ids = torch.arange(n, device=device)
  origins = env.scene.env_origins[:n]
  robot = env.scene["robot"]
  joints = torch.tensor(states.joints, dtype=torch.float32, device=device)
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
  objects = torch.tensor(states.objects, dtype=torch.float32, device=device)
  goals = torch.tensor(states.goals, dtype=torch.float32, device=device)
  command = env.command_manager.get_term(env.command_manager.active_terms[0])
  if rig:
    c, _, _ = table_plane()
    table = torch.cat((origins[:, :2], origins[:, 2:3] + c, _tilt(n, device)), -1)
    env.scene["table"].write_mocap_pose_to_sim(table, env_ids=ids)
  if task == "push_chain":
    _set_chain(command, ids, objects, goals, origins, rig)
    return
  if task == "push_t":
    _set_t(command, ids, objects, goals, origins, rig)
    return
  entity = env.scene[OBJECT[task]]
  if objects.shape[1] == 7:
    pose = torch.cat((origins + objects[:, :3], objects[:, 3:]), -1)
  else:
    rest = command.cfg.object_pose_range.z[0]
    pose = _on_table(origins, objects[:, :2], rest, objects[:, 2], rig)
  entity.write_root_link_pose_to_sim(pose, env_ids=ids)
  entity.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device), env_ids=ids)
  command.target_pos[:n] = origins + goals[:, :3]


def _set_t(
  command: Any, ids: Any, objects: Any, goals: Any, origins: Any, rig: bool
) -> None:
  import torch

  from vbrl.tasks.push_t.goal_marker import GOAL_MARKER_Z

  rest = command.cfg.object_pose_range.z[0]
  pose = _on_table(origins, objects[:, :2], rest, objects[:, 2], rig)
  command.object.write_root_link_pose_to_sim(pose, env_ids=ids)
  command.object.write_root_link_velocity_to_sim(
    torch.zeros(len(ids), 6, device=pose.device), env_ids=ids
  )
  command.target_pos[ids, :2] = origins[:, :2] + goals[:, :2]
  command.target_yaw[ids] = goals[:, 2]
  # A State task has no camera and no marker.
  if command._goal_marker is not None:
    marker = _on_table(origins, goals[:, :2], GOAL_MARKER_Z, goals[:, 2], rig)
    command._goal_marker.write_mocap_pose_to_sim(marker, env_ids=ids)


def _set_chain(
  command: Any, ids: Any, chain: Any, goal: Any, origins: Any, rig: bool
) -> None:
  from vbrl.tasks.push_chain.geometry import centre_link, chain_from_pose
  from vbrl.tasks.push_t.goal_marker import GOAL_MARKER_Z

  command._write_chain(ids, chain, origins)
  command._set_goal(ids, goal, origins)
  if not rig:
    return
  # The command writes chain and outline onto the flat table: put them on the
  # calibrated plane, as _on_table does for the T.
  root = chain_from_pose(chain)[:, centre_link(chain.shape[1] - 2)]
  rest = command.cfg.object_pose_range.z[0]
  command.object.write_root_link_pose_to_sim(
    _on_table(origins, root[:, :2], rest, root[:, 2], True), env_ids=ids
  )
  links = chain_from_pose(goal)
  for k, marker in enumerate(command._goal_markers):
    pose = _on_table(origins, links[:, k, :2], GOAL_MARKER_Z, links[:, k, 2], True)
    marker.write_mocap_pose_to_sim(pose, env_ids=ids)


def render(env: Any, task: str, states: States, rig: bool = False) -> dict[str, Any]:
  set_states(env, task, states, rig)
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()
  obs = env.observation_manager.compute(update_history=True)
  camera = next(s for s in env.scene.sensors.values() if hasattr(s.data, "rgb"))
  return {"obs": obs, "segmentation": camera.data.segmentation}


def env_for(
  task_id: str,
  count: int,
  episode_s: float,
  scene: str | None = None,
  modify: Any = None,
) -> Any:
  # The play config, as runtime.build_env, with another episode length.
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import vbrl.tasks  # noqa: F401
  from vbrl.scenes.builder import replace_scene

  cfg = load_env_cfg(task_id, play=True)
  if scene is not None:
    replace_scene(cfg, scene=scene)
  cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = count, 0, episode_s
  cfg.auto_reset = False
  if modify is not None:
    modify(cfg)
  return ManagerBasedRlEnv(cfg=cfg, device="cuda:0")


def read_states(env: Any, task: str) -> States:
  # Every env's state, relative to its origin, as set_states writes it.
  import torch

  from vbrl.tasks.push_chain.geometry import centre_link
  from vbrl.tasks.push_t.geometry import yaw_from_quat

  command = env.command_manager.get_term(env.command_manager.active_terms[0])
  origins = env.scene.env_origins
  if task == "push_chain":
    links = command.chain_links()[:, centre_link(command.cfg.num_links)]
    objects = torch.cat(
      (links[:, :2] - origins[:, :2], links[:, 2:], command.chain_hinges()), -1
    )
    goals = command.command.clone()
    goals[:, :2] -= origins[:, :2]
  elif task == "lift_cube":
    entity = env.scene[OBJECT[task]]
    objects = torch.cat(
      (entity.data.root_link_pos_w - origins, entity.data.root_link_quat_w), -1
    )
    goals = command.target_pos - origins
  else:
    entity = env.scene[OBJECT[task]]
    xy = entity.data.root_link_pos_w[:, :2] - origins[:, :2]
    objects = torch.cat((xy, yaw_from_quat(entity.data.root_link_quat_w)[:, None]), -1)
    goals = torch.cat(
      (command.target_pos[:, :2] - origins[:, :2], command.target_yaw[:, None]), -1
    )
  joints = env.scene["robot"].data.joint_pos
  return States(*(t.cpu().numpy() for t in (joints, objects, goals)))


def load_policy(env: Any, task_id: str, run: str) -> tuple:
  # A W&B outage (HTTP 5xx) should not end a night's run: retry the download.
  import time

  from vbrl.runtime import CheckpointRef, load_trained_policy

  ref = CheckpointRef(wandb_run_path=f"{PROJECT}/{run}")
  for attempt in range(LOAD_ATTEMPTS):
    try:
      return load_trained_policy(env, task_id=task_id, device="cuda:0", ref=ref)
    except Exception as error:
      remote = type(error).__module__.split(".")[0] in ("wandb", "requests")
      if not remote or attempt == LOAD_ATTEMPTS - 1:
        raise
      print(f"{run}: {error}; retrying in {LOAD_WAIT_S} s", flush=True)
      time.sleep(LOAD_WAIT_S)
  raise RuntimeError(run)


def rollout_states(
  task_id: str,
  run: str,
  count: int,
  every: int,
  episode_s: float,
  reach_m: float | None = None,
) -> tuple[States, dict[str, Any]]:
  # count episodes of the run's policy in the training distribution, every
  # every-th step until the episode ends; with reach_m (Cube Lifting) only until
  # the gripper center first comes within reach_m of the cube, as the real frames.
  import torch

  from vbrl.evaluation.rollout import _reset_completed

  task = task_of(task_id)
  env = env_for(task_id, count, episode_s)
  env, _, policy, _ = load_policy(env, task_id, run)
  raw = env.unwrapped
  robot = raw.scene["robot"]
  site = robot.find_sites(("ee_site",))[0][0]
  alive = torch.ones(count, dtype=torch.bool, device=raw.device)
  records, extras = [], []
  observations = env.get_observations()
  for step in range(raw.max_episode_length):
    with torch.inference_mode():
      observations, _, dones, _ = env.step(policy(observations))
    alive &= ~dones.bool()
    if reach_m is not None:
      cube = raw.scene[OBJECT[task]].data.root_link_pos_w
      gap = torch.linalg.vector_norm(robot.data.site_pos_w[:, site] - cube, dim=-1)
      alive &= gap > reach_m
    if not bool(alive.any()):
      break
    if bool(dones.any()):
      # Ended episodes stay out of the record; the env only needs a reset to step.
      with torch.inference_mode():
        observations = _reset_completed(env, dones.bool())
    if step % every:
      continue
    keep = alive.cpu().numpy()
    records.append(read_states(raw, task).take(keep))
    extras.append(
      {
        "episode": np.flatnonzero(keep),
        "step": np.full(int(keep.sum()), step),
        "ee_site": (robot.data.site_pos_w[:, site] - raw.scene.env_origins)
        .cpu()
        .numpy()[keep],
      }
    )
  env.close()
  states = States(
    *(
      np.concatenate([getattr(r, f) for r in records])
      for f in ("joints", "objects", "goals")
    )
  )
  extra = {key: np.concatenate([e[key] for e in extras]) for key in extras[0]}
  return states, extra


def main(argv: Any = None) -> None:
  from PIL import Image

  from vbrl.scenes.presets import EVALUATION_SCENES

  parser = argparse.ArgumentParser(
    description="Render a real frame's state in simulated scenes."
  )
  parser.add_argument(
    "run", type=Path, help="artifacts/real_eval/<task>/goal<n>/<policy>/run<k>"
  )
  parser.add_argument("--step", type=int, required=True)
  parser.add_argument(
    "--task-id", required=True, help="a visual task ID of the run's task"
  )
  parser.add_argument("--scenes", nargs="*", default=list(EVALUATION_SCENES[:4]))
  parser.add_argument("--out", type=Path, default=Path("artifacts/pairs"))
  args = parser.parse_args(argv)
  images, states, reliable = real_frames(args.run)
  if not reliable[args.step]:
    raise SystemExit(f"The object fit at step {args.step} is unreliable.")
  args.out.mkdir(parents=True, exist_ok=True)
  Image.fromarray(images[args.step]).save(args.out / "real.png")
  state = states.take([args.step])
  for scene in args.scenes:
    env = make_env(args.task_id, scene, 1)
    image = render(env, task_of(args.task_id), state)["obs"]["camera"][0]
    env.close()
    Image.fromarray(image.permute(1, 2, 0).cpu().numpy()).save(
      args.out / f"{scene}.png"
    )
  print(f"{args.out}: real.png and {', '.join(args.scenes)}")


if __name__ == "__main__":
  main()


__all__ = [
  "PROJECT",
  "States",
  "frame_joints",
  "load_policy",
  "make_env",
  "real_intrinsics",
  "real_frames",
  "render",
  "cube_in_gripper",
  "gripper_centres",
  "home_gripper",
  "within_home",
  "real_lift_frames",
  "read_states",
  "rollout_states",
  "env_for",
  "on_rig_table",
  "set_states",
  "table_height",
  "table_plane",
  "task_of",
]
