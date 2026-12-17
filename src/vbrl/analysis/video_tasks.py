from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT as BEHAVIOR
from vbrl.analysis.behavior import REAL_RESULTS, deployed, read_csv

OUT = style.RESULTS / "figures_thesis"
CACHE = style.ANALYSIS.parent / "video_tasks"
TASKS = ("lift_cube", "push_t", "push_chain")
VARIANT = "CompactVit-Svea"
CONTROL_HZ = 20
# Each task shows an episode from its own environments (every third, from its
# column): with one seed, equal indices would draw equal textures.
ENVIRONMENTS = 24
# The display camera: the external camera at three times the policy's 224 px.
DISPLAY = 672
# 4K canvas.
WIDTH, HEIGHT, TILE, GAP, TOP, LEFT = 3840, 2160, 920, 40, 150, 260
FPS = 30
INK, MUTED, BORDER = (11, 11, 11), (110, 108, 104), (201, 199, 193)


def best_trial(task: str) -> dict:
  # The variant's best real trial: a success first, then the highest final overlap
  # (Cube Lifting: the smallest final distance).
  rows = [
    r for r in read_csv(BEHAVIOR / f"real_trials_{task}.csv") if r["variant"] == VARIANT
  ]

  def score(r: dict) -> tuple:
    measure = (
      -float(r["final_distance_m"])
      if task == "lift_cube"
      else float(r["final_overlap"])
    )
    return (r["success"] == "True", measure)

  return max(rows, key=score)


def peak_trial(task: str) -> dict:
  # No real trial succeeds in Chain Pushing: the trial with the highest overlap at
  # any moment (reliable per-frame fits, every FRAME_EVERY step), cut at that moment.
  from vbrl.analysis.feature_analysis import _read
  from vbrl.analysis.real_fits import path

  fits = [r for r in _read(path(task)) if r["reliable"] == "True" and r["overlap"]]
  best = max(fits, key=lambda r: float(r["overlap"]))
  trial = next(
    r
    for r in read_csv(BEHAVIOR / f"real_trials_{task}.csv")
    if r["trial"] == best["trial"]
  )
  return {
    **trial,
    "cut_step": int(best["step"]),
    "peak_overlap": float(best["overlap"]),
  }


COLOR_PICK = {"lift_cube": "brightest", "push_t": "darkest"}


def object_color(image: Any) -> Any:
  # Mean RGB of the red object: green chromaticity well below the image's median.
  from vbrl.rig.measure import CHROMATICITY_MARGIN

  rgb = image.astype(np.float32)
  green = rgb[..., 1] / np.maximum(rgb.sum(-1), 1.0)
  red = (green < np.median(green) - 2 * CHROMATICITY_MARGIN) & (
    rgb[..., 0] > rgb[..., 2]
  )
  return rgb[red].mean(0) if red.any() else np.zeros(3)


def simulate(task: str, variant: str, trial: str, steps: int) -> dict:
  # The deployed policy from the real trial's start and goal, as the control
  # experiment runs it, for the trial's number of steps in the training distribution;
  # a second, calibrated external camera without jitter records for display.
  import dataclasses

  import torch

  from vbrl.analysis.control import OUTCOME, SUCCESS, _start_at, configurations
  from vbrl.analysis.dataset import task_id
  from vbrl.analysis.pairs import CAMERA_DR, env_for, load_policy
  from vbrl.evaluation.rollout import _reset_completed

  def modify(cfg: Any) -> None:
    for name in CAMERA_DR:
      cfg.events.pop(name, None)
    sensor = next(s for s in cfg.scene.sensors if hasattr(s, "data_types"))
    display = dataclasses.replace(
      sensor,
      name="display_cam",
      camera_name="robot/display_cam",
      width=DISPLAY,
      height=DISPLAY,
      data_types=("rgb",),
    )
    cfg.scene.sensors = (*cfg.scene.sensors, display)
    # A camera renders at one resolution: a copy of the external camera for display.
    robot = cfg.scene.entities["robot"]
    build = robot.spec_fn

    def spec_fn() -> Any:
      spec = build()
      source = spec.camera("external_cam")
      copy = source.parent.add_camera(name="display_cam")
      copy.pos, copy.quat, copy.fovy = source.pos, source.quat, source.fovy
      copy.mode = source.mode
      return spec

    robot.spec_fn = spec_fn

  config = next(c for c in configurations(task) if c["trial"] == trial)
  policy_task = task_id(task, variant)
  env = env_for(policy_task, ENVIRONMENTS, steps / CONTROL_HZ, modify=modify)
  _start_at(env, task, [config], ENVIRONMENTS)
  env, _, policy, _ = load_policy(env, policy_task, deployed(task)[variant])
  raw = env.unwrapped
  command = raw.command_manager.get_term(raw.command_manager.active_terms[0])
  camera = raw.scene.sensors["display_cam"]
  env.seed(0)
  observations, _ = env.reset()
  frames = [camera.data.rgb.cpu().numpy().astype(np.uint8)]
  alive = torch.ones(ENVIRONMENTS, dtype=torch.bool, device=raw.device)
  ended = np.full(ENVIRONMENTS, steps)
  final = torch.zeros(ENVIRONMENTS, device=raw.device)
  success = torch.zeros(ENVIRONMENTS, device=raw.device)
  for step in range(1, steps + 1):
    with torch.inference_mode():
      observations, _, dones, _ = env.step(policy(observations))
    frames.append(camera.data.rgb.cpu().numpy().astype(np.uint8))
    final = torch.where(alive, command.metrics[OUTCOME[task]], final)
    success = torch.where(alive, command.metrics[SUCCESS[task]], success)
    stopped = (alive & dones.bool()).cpu().numpy()
    ended[stopped] = step
    alive &= ~dones.bool()
    if bool(dones.any()) and step < steps:
      with torch.inference_mode():
        observations = _reset_completed(env, dones.bool())
  env.close()
  final, success = final.cpu().numpy(), success.cpu().numpy()
  # The episode shown: one that ran the whole trial, succeeded, best outcome.
  order = sorted(
    range(TASKS.index(task), ENVIRONMENTS, len(TASKS)),
    key=lambda k: (ended[k] >= steps, success[k] > 0.5, final[k]),
    reverse=True,
  )
  k = order[0]
  if task in COLOR_PICK:
    # Among the successful episodes, the object's color decides, so that the cube and
    # the T show different draws of the training color range.
    good = [i for i in order if ended[i] >= steps and success[i] > 0.5] or [k]
    brightness = {i: object_color(frames[0][i]).sum() for i in good}
    k = (max if COLOR_PICK[task] == "brightest" else min)(good, key=brightness.get)
  video = np.stack([f[k] for f in frames])
  return {
    "frames": video,
    "environment": k,
    "final": float(final[k]),
    "success": bool(success[k] > 0.5),
    "successes": int((success > 0.5).sum()),
  }


def sim_video(task: str, variant: str, trial: str, steps: int, force: bool) -> dict:
  path = CACHE / f"{task}.npz"
  if path.is_file() and not force:
    data = np.load(path)
    return {"frames": data["frames"], **json.loads(str(data["meta"]))}
  out = simulate(task, variant, trial, steps)
  meta = {k: v for k, v in out.items() if k != "frames"}
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, frames=out["frames"], meta=json.dumps(meta))
  return out


def real_video(task: str, trial: str) -> Any:
  # The external camera's recording at the policy rate (Cube Lifting's policy sees
  # the wrist camera; the external one was recorded alongside).
  return np.load(REAL_RESULTS / task / trial / "trace.npz")["external_frames"]


def _font(size: int) -> Any:
  from pathlib import Path as P

  import matplotlib
  from PIL import ImageFont

  return ImageFont.truetype(
    str(P(matplotlib.get_data_path()) / "fonts" / "ttf" / "cmr10.ttf"), size
  )


def _tile(image: Any) -> Any:
  import cv2

  return cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_LANCZOS4)


def background(columns: list[str]) -> tuple[Any, list[tuple[int, int]]]:
  from PIL import Image, ImageDraw

  canvas = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
  draw = ImageDraw.Draw(canvas)
  width = LEFT + 3 * TILE + 2 * GAP
  x0 = (WIDTH - width) // 2 + LEFT
  y0 = (HEIGHT - TOP - 2 * TILE - GAP) // 2 + TOP
  title = _font(72)
  for c, name in enumerate(columns):
    x = x0 + c * (TILE + GAP) + TILE // 2
    draw.text((x, y0 - 45), name, font=title, fill=INK, anchor="ms")
  label = _font(64)
  for r, name in enumerate(("Simulation", "Real robot")):
    text = Image.new("RGBA", (TILE, 110), (255, 255, 255, 0))
    ImageDraw.Draw(text).text((TILE // 2, 55), name, font=label, fill=INK, anchor="mm")
    rotated = text.rotate(90, expand=True)
    y = y0 + r * (TILE + GAP)
    canvas.paste(rotated, (x0 - 130, y), rotated)
  slots = [
    (x0 + c * (TILE + GAP), y0 + r * (TILE + GAP)) for r in range(2) for c in range(3)
  ]
  for x, y in slots:
    draw.rectangle((x - 3, y - 3, x + TILE + 2, y + TILE + 2), outline=BORDER, width=3)
  return np.asarray(canvas), slots


def compose(sims: list[Any], reals: list[Any], columns: list[str], path: Path) -> Path:
  # Real time: one frame per policy step at CONTROL_HZ, written at FPS; a finished
  # column holds its last frame.
  from PIL import Image, ImageDraw

  base, slots = background(columns)
  length = max(max(len(s) for s in sims), max(len(r) for r in reals))
  clock = _font(48)
  import imageio_ffmpeg

  command = [
    imageio_ffmpeg.get_ffmpeg_exe(),
    "-y",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-s",
    f"{WIDTH}x{HEIGHT}",
    "-r",
    str(CONTROL_HZ),
    "-i",
    "-",
    "-vf",
    f"fps={FPS}",
    "-c:v",
    "libx264",
    "-preset",
    "slow",
    "-crf",
    "14",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    str(path),
  ]
  path.parent.mkdir(parents=True, exist_ok=True)
  writer = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
  for step in range(length):
    frame = base.copy()
    videos = [*sims, *reals]
    for (x, y), video in zip(slots, videos, strict=True):
      frame[y : y + TILE, x : x + TILE] = _tile(video[min(step, len(video) - 1)])
    image = Image.fromarray(frame)
    ImageDraw.Draw(image).text(
      (slots[2][0] + TILE, slots[2][1] - 45),
      f"{step / CONTROL_HZ:4.1f} s",
      font=clock,
      fill=MUTED,
      anchor="rs",
    )
    writer.stdin.write(np.asarray(image).tobytes())
  writer.stdin.close()
  writer.wait()
  return path


def downscale(path: Path, target: Path) -> Path:
  import imageio_ffmpeg

  subprocess.run(
    [
      imageio_ffmpeg.get_ffmpeg_exe(),
      "-y",
      "-i",
      str(path),
      "-vf",
      "scale=1920:1080:flags=lanczos",
      "-c:v",
      "libx264",
      "-preset",
      "slow",
      "-crf",
      "16",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      str(target),
    ],
    check=True,
    stderr=subprocess.DEVNULL,
  )
  return target


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Video: simulation against the real robot."
  )
  parser.add_argument("--force", action="store_true", help="run the simulation again")
  args = parser.parse_args(argv)
  sims, reals, sources = [], [], []
  trials = {t: best_trial(t) for t in TASKS if t != "push_chain"}
  trials["push_chain"] = peak_trial("push_chain")
  # Every column as long as Chain Pushing up to its peak; a column that ends earlier
  # holds its last frame.
  length = trials["push_chain"]["cut_step"] + 1
  for task in TASKS:
    trial = trials[task]
    real = real_video(task, trial["trial"])[:length]
    sim = sim_video(task, trial["variant"], trial["trial"], length - 1, args.force)
    sims.append(sim["frames"])
    reals.append(real)
    sources.append(
      {
        "task": task,
        "variant": trial["variant"],
        "real_trial": trial["trial"],
        "real_success": trial["success"],
        "real_final_overlap": trial.get("final_overlap", ""),
        "real_peak_overlap": trial.get("peak_overlap", ""),
        "real_cut_step": trial.get("cut_step", ""),
        "real_final_distance_m": trial["final_distance_m"],
        "policy_run": deployed(task)[trial["variant"]],
        "video_steps": length,
        "sim_environment": sim["environment"],
        "sim_success": sim["success"],
        "sim_final": sim["final"],
        "sim_successes": f"{sim['successes']} of {ENVIRONMENTS} environments",
      }
    )
    print(task, sources[-1], flush=True)
  columns = [style.TASKS[t].name for t in TASKS]
  video = compose(sims, reals, columns, OUT / "video_tasks_4k.mp4")
  print(video)
  print(downscale(video, OUT / "video_tasks_1080p.mp4"))
  from vbrl.analysis.behavior import write_csv

  print(write_csv(OUT / "video_tasks_sources.csv", sources))


if __name__ == "__main__":
  main()


__all__ = ["best_trial", "compose", "simulate"]
