from __future__ import annotations

import argparse
import math
from typing import Any

from vbrl.analysis.behavior import OUT, deployed, write_csv
from vbrl.analysis.control import configurations, episodes
from vbrl.analysis.dataset import task_id

TASKS = ("push_t", "push_chain")
VARIANTS = ("CompactVit-Svea", "DinoV2ViTS14-AfaFull6")
# The chain trials' camera settings left the whole image less saturated (the table
# 0.40 against Push-T's 0.50): the image blended toward its grey by these factors.
SATURATIONS = (1.0, 0.9, 0.8, 0.7)
SATURATION_VARIANTS = (
  "CompactVit-Svea",
  "NatureCnn-FlattenRelu",
  "DinoV2ViTS14-AfaFull6",
)
# A systematic perception error: the policy's image shifted by this many pixels, in
# one of 8 directions per episode (on the external camera ~3-4 mm per px).
SHIFTS_PX = (0, 2, 4, 8)
DIRECTIONS = 8
REPEATS = 16


def _shift(images: Any, dx: int, dy: int) -> Any:
  import torch.nn.functional as F

  pad = (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0))
  height, width = images.shape[-2:]
  padded = F.pad(images.float(), pad, mode="replicate")
  top, left = max(-dy, 0), max(-dx, 0)
  return padded[..., top : top + height, left : left + width].to(images.dtype)


def shifted(pixels: int) -> Any:
  # Env k's image shifted by pixels toward direction k % DIRECTIONS.
  def modify(cfg: Any) -> None:
    term = next(iter(cfg.observations["camera"].terms.values()))
    original = term.func

    def func(env: Any, **params: Any) -> Any:
      images = original(env, **params)
      out = images.clone()
      for d in range(DIRECTIONS):
        angle = 2 * math.pi * d / DIRECTIONS
        dx, dy = round(pixels * math.cos(angle)), round(pixels * math.sin(angle))
        out[d::DIRECTIONS] = _shift(images[d::DIRECTIONS], dx, dy)
      return out

    term.func = func

  return modify


def desaturated(factor: float) -> Any:
  # Every image blended toward its own luminance: saturation times factor.
  def modify(cfg: Any) -> None:
    term = next(iter(cfg.observations["camera"].terms.values()))
    original = term.func

    def func(env: Any, **params: Any) -> Any:
      images = original(env, **params)
      rgb = images.float()
      grey = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
      return (grey + factor * (rgb - grey)).round().clamp(0, 255).to(images.dtype)

    term.func = func

  return modify


def saturation_run(task: str) -> list[dict]:
  configs = configurations(task)
  rows = []
  for variant in SATURATION_VARIANTS:
    run_id = deployed(task)[variant]
    mine = [c for c in configs if c["variant"] == variant]
    for factor in SATURATIONS:
      for row in episodes(
        task, task_id(task, variant), run_id, mine, REPEATS, desaturated(factor)
      ):
        rows.append({"task": task, "variant": variant, "saturation": factor, **row})
      print(f"{task} {variant} saturation x{factor}: done", flush=True)
  return rows


def run(task: str) -> list[dict]:
  configs = configurations(task)
  rows = []
  for variant in VARIANTS:
    run_id = deployed(task)[variant]
    mine = [c for c in configs if c["variant"] == variant]
    for pixels in SHIFTS_PX:
      for row in episodes(
        task, task_id(task, variant), run_id, mine, REPEATS, shifted(pixels)
      ):
        rows.append({"task": task, "variant": variant, "shift_px": pixels, **row})
      print(f"{task} {variant} {pixels} px: done", flush=True)
  return rows


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Success from the real starts with the policy's image shifted."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--saturation", action="store_true", help="desaturation test")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    if args.saturation:
      print(write_csv(OUT / f"saturation_{task}.csv", saturation_run(task)))
    else:
      print(write_csv(OUT / f"error_tolerance_{task}.csv", run(task)))


if __name__ == "__main__":
  main()


__all__ = [
  "SATURATIONS",
  "SHIFTS_PX",
  "desaturated",
  "run",
  "saturation_run",
  "shifted",
]
