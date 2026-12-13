from __future__ import annotations

import argparse
import colorsys
from typing import Any

import numpy as np

from vbrl.analysis.behavior import OUT, deployed, write_csv
from vbrl.analysis.colors import CHANNELS, _hsv, _parts
from vbrl.analysis.control import configurations, episodes
from vbrl.analysis.dataset import (
  RENDER_VARIANT,
  TRAINING,
  _geoms,
  probe_states,
  task_id,
)
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.mechanism import OUT as MECHANISM

TASKS = ("push_t", "push_chain")
VARIANTS = ("CompactVit-Svea", "NatureCnn-FlattenRelu", "DinoV2ViTS14-AfaFull6")
# Candidate albedos: the training range's centre with its saturation and brightness
# scaled; each simulated world renders one candidate.
SATURATION = (1.0, 0.8, 0.6, 0.45, 0.3)
VALUE = (0.6, 0.8, 1.0, 1.3, 1.7, 2.2)
VIEWS = 16
REPEATS = 16
SEED = 0


def _centre(ranges: Any) -> tuple:
  ranges = ranges.values() if isinstance(ranges, dict) else ranges
  return tuple((low + high) / 2 for low, high in ranges)


def _candidates(rgb: tuple) -> list[tuple]:
  h, s, v = colorsys.rgb_to_hsv(*rgb)
  return [
    colorsys.hsv_to_rgb(h, min(s * a, 1.0), min(v * b, 1.0))
    for a in SATURATION
    for b in VALUE
  ]


def _real(task: str) -> dict[str, Any]:
  # The real frames' mean HSV per part (colors.measure), hue circular.
  rows = [
    r for r in _read(MECHANISM / f"colors_{task}.csv.gz") if r["source"] == "real"
  ]
  out = {}
  for part in ("object", "goal"):
    mine = np.array(
      [[float(r[c]) for c in CHANNELS] for r in rows if r["part"] == part]
    )
    angle = np.radians(mine[:, 0])
    hue = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) % 360
    out[part] = np.array([hue, mine[:, 1].mean(), mine[:, 2].mean()])
  return out


def _materials(env: Any, cfg_events: dict) -> dict[str, Any]:
  import torch

  model = env.sim.mj_model
  asset = cfg_events["object_color"].params["asset_cfg"]
  entity = asset.name
  objects = [model.material(f"{entity}/{n}").id for n in asset.material_names]
  goals = torch.cat(
    [
      env.scene[n].indexing.mat_ids
      for n in cfg_events["goal_color"].params["entity_names"]
    ]
  )
  return {"object": torch.tensor(objects, device=env.device), "goal": goals}


def calibrate(task: str) -> list[dict]:
  # Every candidate in its own world under the training appearance (lighting and
  # table randomized), the object and goal pinned to it; the mean HSV inside their
  # masks over VIEWS probe states, as colors.measure does for the real frames.
  import mujoco
  import torch
  from mjlab.tasks.registry import load_env_cfg

  from vbrl.analysis.pairs import make_env, render

  events = load_env_cfg(task_id(task, RENDER_VARIANT), play=True).events
  objects = _candidates(_centre(events["object_color"].params["ranges"]))
  goals = _candidates(_centre(events["goal_color"].params["ranges"]))
  env = make_env(
    task_id(task, RENDER_VARIANT), TRAINING, len(objects), segmentation=True, rig=True
  )
  materials = _materials(env, events)
  selected = {
    k: torch.tensor(v, device=env.device) for k, v in _geoms(env, task).items()
  }
  states = probe_states(task, "train")
  rng = np.random.default_rng(SEED)
  seen: dict = {
    (k, part): [] for k in range(len(objects)) for part in ("object", "goal")
  }
  for _ in range(VIEWS):
    env.reset()
    for part, colours in (("object", objects), ("goal", goals)):
      rgb = torch.tensor(colours, dtype=torch.float32, device=env.device)
      worlds = torch.arange(len(colours), device=env.device)[:, None]
      env.sim.model.mat_rgba[worlds, materials[part], :3] = rgb[:, None]
    pick = rng.choice(len(states), len(objects), False)
    out = render(env, task, states.take(pick), rig=True)
    ids, kinds = out["segmentation"].unbind(-1)
    geom = kinds == int(mujoco.mjtObj.mjOBJ_GEOM)
    masks = {k: (geom & v[ids.clamp(min=0)]).cpu().numpy() for k, v in selected.items()}
    images = out["obs"]["camera"].cpu().numpy()
    for k in range(len(objects)):
      for part, mask in _parts(masks, k).items():
        value = _hsv(images[k].transpose(1, 2, 0), mask)
        if value is not None:
          seen[(k, part)].append(value)
  env.close()
  rows = []
  for (k, part), values in seen.items():
    if values:
      mean = np.array(values).mean(0)
      rgb = (objects if part == "object" else goals)[k]
      rows.append(
        {
          "task": task,
          "part": part,
          "candidate": k,
          "r": rgb[0],
          "g": rgb[1],
          "b": rgb[2],
          **dict(zip(CHANNELS, mean, strict=True)),
        }
      )
  return rows


def best(task: str, rows: list[dict]) -> dict[str, tuple]:
  # The candidate whose rendered saturation and brightness are closest to the real.
  real = _real(task)
  out = {}
  for part in ("object", "goal"):
    mine = [r for r in rows if r["part"] == part]
    cost = [
      (r["saturation"] - real[part][1]) ** 2 + (r["value"] - real[part][2]) ** 2
      for r in mine
    ]
    chosen = mine[int(np.argmin(cost))]
    out[part] = (chosen["r"], chosen["g"], chosen["b"])
    chosen["chosen"] = True
    chosen["real_saturation"], chosen["real_value"] = real[part][1], real[part][2]
  return out


def pinned(colours: dict[str, tuple]) -> Any:
  def modify(cfg: Any) -> None:
    obj, goal = colours["object"], colours["goal"]
    cfg.events["object_color"].params["ranges"] = {i: (c, c) for i, c in enumerate(obj)}
    cfg.events["goal_color"].params["ranges"] = tuple((c, c) for c in goal)

  return modify


def run(task: str) -> list[dict]:
  calibration = calibrate(task)
  colours = best(task, calibration)
  write_csv(OUT / f"color_match_calibration_{task}.csv", calibration)
  configs = configurations(task)
  rows = []
  for variant in VARIANTS:
    mine = [c for c in configs if c["variant"] == variant]
    for row in episodes(
      task,
      task_id(task, variant),
      deployed(task)[variant],
      mine,
      REPEATS,
      pinned(colours),
    ):
      rows.append({"task": task, "variant": variant, "colours": "real measured", **row})
    print(f"{task} {variant}: done", flush=True)
  return rows


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Success from the real starts with object and goal in their real colors."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    print(write_csv(OUT / f"color_match_{task}.csv", run(task)))


if __name__ == "__main__":
  main()


__all__ = ["best", "calibrate", "pinned", "run"]
