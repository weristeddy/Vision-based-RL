from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.dataset import (
  REFERENCE,
  folder,
  in_view,
  probe_states,
  probe_targets,
  task_id,
)
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS
from vbrl.analysis.probes import (
  PROBES,
  SETTING,
  TARGETS,
  decode,
  errors,
  fit,
  split,
  targets,
)

PROJECT = "eduard-nicolae-robot-learning/mjlab"
BATCH = 64
GRADCAM_BATCH = 16
STATE_PAIR_SEED = 0
SETS = ("train", "real", "real_sim")


def load_student(task: str, variant: str, run: str) -> Any:
  from vbrl.analysis.pairs import load_policy, make_env

  env = make_env(task_id(task, variant), REFERENCE, 1)
  _, runner, _, _ = load_policy(env, task_id(task, variant), run)
  env.close()
  return runner.alg.student.eval()


def features(model: Any, images: Any) -> Any:
  import torch

  encoder, out = model.cnns["camera"], []
  with torch.no_grad():
    for start in range(0, len(images), BATCH):
      batch = torch.as_tensor(images[start : start + BATCH], device="cuda:0")
      out.append(encoder(batch).float().cpu().numpy())
  return np.concatenate(out)


def _batches(data: Any):
  import torch
  from tensordict import TensorDict

  groups = [key for key in data if key.startswith("obs_")]
  for start in range(0, len(data["obs_camera"]), GRADCAM_BATCH):
    part = slice(start, start + GRADCAM_BATCH)
    obs = {g[4:]: torch.as_tensor(data[g][part], device="cuda:0") for g in groups}
    yield TensorDict(obs, batch_size=[len(obs["camera"])])


def hirescam(model: Any, data: Any, config: Any, layer: Any = None) -> Any:
  import torch

  from vbrl.analysis.gradcam import gradcam

  return torch.cat([gradcam(model, obs, config, layer).cpu() for obs in _batches(data)])


def _write(path: Path, rows: list[dict]) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  with gzip.open(path, "wt", newline="") as handle:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
  return path


def _read(path: Path) -> list[dict]:
  if not path.is_file():
    return []
  with gzip.open(path, "rt") as handle:
    return list(csv.DictReader(handle))


def raw_paths(task: str) -> dict[str, Path]:
  root = RESULTS / "features"
  return {
    "probes": root / "probes" / f"probe_per_image_{task}.csv.gz",
    "distance": root / "distance" / f"distance_pairs_{task}.csv.gz",
    "jaccard": root / "hirescam" / f"jaccard_per_image_{task}.csv.gz",
    "settings": root / "probes" / f"probe_settings_{task}.csv.gz",
  }


def fingerprint(data: dict) -> str:
  # Same counts are not the same images: hash a sample of every set's pixels.
  import hashlib

  digest = hashlib.sha1()
  for name in SETS:
    images = data[name]["obs_camera"]
    digest.update(np.ascontiguousarray(images[:: max(len(images) // 64, 1)]).tobytes())
  return digest.hexdigest()


def cached_features(task: str, variant: str, run: str, data: dict, model) -> dict:
  path = ANALYSIS / task / "features" / f"{variant}.npz"
  if path.is_file():
    cached = dict(np.load(path))
    if str(cached["run"]) == run and str(cached.get("images")) == fingerprint(data):
      return cached
  model = model()
  feats = {name: features(model, data[name]["obs_camera"]) for name in SETS}
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, run=run, images=fingerprint(data), **feats)
  return feats


def cached_maps(task: str, variant: str, data: dict, model) -> dict:
  from vbrl.vision.architectures import ARCHITECTURES

  path = ANALYSIS / task / "hirescam" / f"{variant}.npz"
  if path.is_file():
    cached = dict(np.load(path))
    same = all(
      np.array_equal(cached[key], data["real"][key]) for key in ("trial", "step")
    )
    if "scale" in cached and same:
      return cached
  model = model()
  raw = {
    name: hirescam(model, data[name], ARCHITECTURES[variant]).numpy()
    for name in ("real", "real_sim")
  }
  # AFA maps reach only ~1e-7, below float16's range: store them divided by the
  # variant's largest value, with that scale.
  scale = max(float(m.max()) for m in raw.values()) or 1.0
  maps = {name: (m / scale).astype(np.float16) for name, m in raw.items()}
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    path,
    real=maps["real"],
    real_sim=maps["real_sim"],
    scale=scale,
    images=fingerprint(data),
    trial=data["real"]["trial"],
    step=data["real"]["step"],
  )
  return {**maps, "scale": scale}


def _pairs_file(task: str, data: dict) -> None:
  path = ANALYSIS / task / "hirescam" / "pairs.npz"
  if path.is_file() and len(np.load(path)["trial"]) == len(data["real"]["trial"]):
    return
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    path,
    real_image=data["real"]["obs_camera"],
    sim_image=data["real_sim"]["obs_camera"],
    mask=data["real_sim"]["masks"],
    trial=data["real"]["trial"],
    step=data["real"]["step"],
  )


def probe_rows(
  task: str, variant: str, feats: dict, data: dict, states, chosen: Any = None
) -> tuple:
  # Fitted on 80 % of the probe states (whole episodes); tested on the held-out
  # 20 %, on the twins and on the real frames (twin and real share the state, so
  # real / twin isolates the image gap). Reference: predicting the training mean.
  # An IN_VIEW target uses only the states and pairs that show its part.
  test = split(states["episode"])
  train_targets = probe_targets(task, probe_states(task, "train"))
  pair_targets = probe_targets(task, probe_states(task, "real"))
  rows, settings = [], []
  for target in chosen or TARGETS[task]:
    spec = TARGETS[task][target]
    seen, shown = in_view(task, "train", target), in_view(task, "real", target)
    fitted, held_out = ~test & seen, test & seen
    pairs = {
      "pair": np.flatnonzero(shown),
      "trial": data["real"]["trial"].astype(str)[shown],
      "step": data["real"]["step"][shown],
    }
    held = {
      "state": np.flatnonzero(held_out),
      "episode": states["episode"][held_out],
      "step": states["step"][held_out],
      "source": states["source"][held_out],
    }
    names = (*spec[0], *spec[1])
    train = train_targets[target]
    mean = targets(spec, train[fitted]).mean(0)
    truth = pair_targets[target][shown]
    sets = [
      ("none", "mean_baseline", np.tile(mean, (len(truth), 1)), truth, pairs),
      (
        "none",
        "mean_baseline_test",
        np.tile(mean, (len(train[held_out]), 1)),
        train[held_out],
        held,
      ),
    ]
    for probe in PROBES:
      predict, setting = fit(
        probe, spec, feats["train"][fitted], train[fitted], states["episode"][fitted]
      )
      settings.append(
        {
          "task": task,
          "variant": variant,
          "target": target,
          "probe": probe,
          "setting": SETTING[probe],
          "value": setting,
        }
      )
      sets += [
        (probe, "test", predict(feats["train"][held_out]), train[held_out], held),
        (probe, "real_sim", predict(feats["real_sim"][shown]), truth, pairs),
        (probe, "real", predict(feats["real"][shown]), truth, pairs),
      ]
    for probe, name, predicted, values, ids in sets:
      decoded = decode(spec, predicted)
      err = errors(spec, predicted, values)
      for k in range(len(values)):
        row = {
          "task": task,
          "variant": variant,
          "target": target,
          "probe": probe,
          "set": name,
        }
        row.update({key: value[k] for key, value in ids.items()})
        for i, c in enumerate(names):
          row[f"true_{c}"] = float(values[k, i])
          row[f"pred_{c}"] = float(decoded[k, i])
        row.update({key: float(value[k]) for key, value in err.items()})
        rows.append(row)
  return rows, settings


def state_partners(trials: Any, seed: int = STATE_PAIR_SEED) -> Any:
  # A random twin from another trial: frames of one trial show nearly one state.
  rng = np.random.default_rng(seed)
  trials = np.asarray(trials)
  return np.array(
    [rng.choice(np.flatnonzero(trials != trial)) for trial in trials], dtype=int
  )


def distance_rows(task: str, variant: str, feats: dict, data: dict) -> list:
  from vbrl.analysis.distance import cosine_distance

  trials = data["real"]["trial"]
  partner = state_partners(trials)
  d_state = cosine_distance(feats["real_sim"], feats["real_sim"][partner])
  d_real = cosine_distance(feats["real"], feats["real_sim"])
  rows = []
  for kind, values, others in (("state", d_state, partner), ("real", d_real, None)):
    for k, value in enumerate(values):
      rows.append(
        {
          "task": task,
          "variant": variant,
          "kind": kind,
          "pair": k,
          "other": int(others[k]) if others is not None else k,
          "trial": str(trials[k]),
          "step": int(data["real"]["step"][k]),
          "cosine_distance": float(value),
        }
      )
  return rows


def jaccard_rows(task: str, variant: str, maps: dict, data: dict) -> list[dict]:
  import torch

  from vbrl.analysis.gradcam import jaccard

  masks = torch.as_tensor(data["real_sim"]["masks"])
  rows = []
  for name, image in (("real_sim", "sim_twin"), ("real", "real")):
    values = jaccard(torch.as_tensor(maps[name].astype(np.float32)), masks).numpy()
    for k, value in enumerate(values):
      rows.append(
        {
          "task": task,
          "variant": variant,
          "image": image,
          "pair": k,
          "trial": str(data["real"]["trial"][k]),
          "step": int(data["real"]["step"][k]),
          "mask_pixels": int(masks[k].sum()),
          "jaccard": float(value),
        }
      )
  return rows


def analyse(task: str, variants: dict[str, str], force: bool) -> list[Path]:
  root = folder(task)
  data = {name: dict(np.load(root / f"{name}.npz")) for name in SETS}
  states = dict(np.load(root / "states.npz"))
  _pairs_file(task, data)
  paths = raw_paths(task)
  old = {key: _read(path) for key, path in paths.items()}
  fresh: dict[str, list] = {key: [] for key in paths}
  test = split(states["episode"])
  per_target = {
    target: (2 * len(PROBES) + 1) * int(in_view(task, "real", target).sum())
    + (len(PROBES) + 1) * int((test & in_view(task, "train", target)).sum())
    for target in TARGETS[task]
  }
  for variant, run in variants.items():

    def count(key: str, variant: str = variant, **match) -> int:
      return sum(
        r["variant"] == variant and all(r[k] == v for k, v in match.items())
        for r in old[key]
      )

    todo = [
      target
      for target, expected in per_target.items()
      if force
      or count("probes", target=target) != expected
      or count("settings", target=target) != len(PROBES)
    ]
    others = {
      key: force or count(key) != 2 * len(data["real"]["trial"])
      for key in ("distance", "jaccard")
    }
    for key in ("probes", "settings"):
      fresh[key] += [
        r for r in old[key] if r["variant"] == variant and r["target"] not in todo
      ]
    for key, redo in others.items():
      if not redo:
        fresh[key] += [r for r in old[key] if r["variant"] == variant]
    if not todo and not any(others.values()):
      continue
    loaded: list = []

    def model(loaded=loaded, variant=variant, run=run):
      if not loaded:
        loaded.append(load_student(task, variant, run))
      return loaded[0]

    feats = cached_features(task, variant, run, data, model)
    if todo:
      probes, settings = probe_rows(task, variant, feats, data, states, todo)
      fresh["probes"] += probes
      fresh["settings"] += settings
    if others["distance"]:
      fresh["distance"] += distance_rows(task, variant, feats, data)
    if others["jaccard"]:
      maps = cached_maps(task, variant, data, model)
      fresh["jaccard"] += jaccard_rows(task, variant, maps, data)
    print(f"{task} {variant}: {', '.join(todo) or 'probes kept'}", flush=True)
  return [_write(paths[key], rows) for key, rows in fresh.items() if rows]


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import deployed

  parser = argparse.ArgumentParser(
    description="Probes, feature distance and HiResCAM per deployed student."
  )
  parser.add_argument("--task", required=True, choices=TASKS)
  parser.add_argument("--variant", action="append", help="default: every deployed")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  variants = deployed(args.task)
  if args.variant:
    variants = {v: variants[v] for v in args.variant}
  for path in analyse(args.task, variants, args.force):
    print(path)


if __name__ == "__main__":
  main()


__all__ = ["analyse", "features", "load_student", "raw_paths"]
