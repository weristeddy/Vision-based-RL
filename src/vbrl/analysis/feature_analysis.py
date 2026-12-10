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
  probe_states,
  probe_targets,
  task_id,
)
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS
from vbrl.analysis.probes import TARGETS, decode, errors, fit, split, targets

PROJECT = "eduard-nicolae-robot-learning/mjlab"
BATCH = 64
GRADCAM_BATCH = 16
STATE_PAIR_SEED = 0
KNN_NEIGHBORS = 10
SETS = ("train", "real", "real_sim")


def load_student(task: str, variant: str, run: str) -> Any:
  from vbrl.analysis.pairs import make_env
  from vbrl.runtime import CheckpointRef, load_trained_policy

  env = make_env(task_id(task, variant), REFERENCE, 1)
  ref = CheckpointRef(wandb_run_path=f"{PROJECT}/{run}")
  _, runner, _, _ = load_trained_policy(
    env, task_id=task_id(task, variant), device=env.device, ref=ref
  )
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
    if "scale" in cached and str(cached.get("images")) == fingerprint(data):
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


def fit_probe(spec: Any, features: Any, values: Any, clip: bool = True) -> Any:
  # A linear map is unbounded: a few unfamiliar twins were sent metres away. Keep
  # positions inside the range the probe was trained on.
  probe = fit(features, targets(spec, values))
  count = len(spec[0])
  low, high = values[:, :count].min(0), values[:, :count].max(0)

  def predict(x: Any) -> Any:
    out = probe.predict(x)
    if clip:
      out[:, :count] = np.clip(out[:, :count], low, high)
    return out

  return predict


def fit_knn(spec: Any, features: Any, values: Any) -> Any:
  # Nonlinear reference: how much the features hold beyond a linear readout.
  from sklearn.neighbors import KNeighborsRegressor
  from sklearn.pipeline import make_pipeline
  from sklearn.preprocessing import StandardScaler

  model = make_pipeline(
    StandardScaler(), KNeighborsRegressor(n_neighbors=KNN_NEIGHBORS, weights="distance")
  ).fit(features, targets(spec, values))
  return model.predict


def fit_unclipped(spec: Any, features: Any, values: Any) -> Any:
  return fit_probe(spec, features, values, clip=False)


PROBES = {"linear": fit_probe, "linear_unclipped": fit_unclipped, "knn": fit_knn}


def probe_rows(task: str, variant: str, feats: dict, data: dict, states) -> list[dict]:
  # Fitted on 80 % of the rollout episodes; tested on the held-out 20 %, on the
  # twins and on the real frames (twin and real share the state, so real / twin
  # isolates the image gap). Reference: predicting the training mean.
  test = split(states["episode"])
  train_targets = probe_targets(task, probe_states(task, "train"))
  pair_targets = probe_targets(task, probe_states(task, "real"))
  pairs = {
    "pair": np.arange(len(data["real"]["trial"])),
    "trial": data["real"]["trial"].astype(str),
    "step": data["real"]["step"],
  }
  held = {
    "state": np.flatnonzero(test),
    "episode": states["episode"][test],
    "step": states["step"][test],
  }
  rows = []
  for target, spec in TARGETS[task].items():
    names = (*spec[0], *spec[1])
    train = train_targets[target]
    mean = targets(spec, train[~test]).mean(0)
    truth = pair_targets[target]
    sets = []
    for probe, fitter in PROBES.items():
      predict = fitter(spec, feats["train"][~test], train[~test])
      sets += [
        (probe, "test", predict(feats["train"][test]), train[test], held),
        (probe, "real_sim", predict(feats["real_sim"]), truth, pairs),
        (probe, "real", predict(feats["real"]), truth, pairs),
      ]
    sets.append(("none", "mean_baseline", np.tile(mean, (len(truth), 1)), truth, pairs))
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
  return rows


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
  for variant, run in variants.items():
    expected = {
      "probes": len(TARGETS[task])
      * (
        (2 * len(PROBES) + 1) * len(data["real"]["trial"])
        + len(PROBES) * int(split(states["episode"]).sum())
      ),
      "distance": 2 * len(data["real"]["trial"]),
      "jaccard": 2 * len(data["real"]["trial"]),
    }
    done = all(
      sum(r["variant"] == variant for r in old[key]) == count
      for key, count in expected.items()
    )
    if done and not force:
      for key in paths:
        fresh[key] += [r for r in old[key] if r["variant"] == variant]
      continue
    loaded: list = []

    def model(loaded=loaded, variant=variant, run=run):
      if not loaded:
        loaded.append(load_student(task, variant, run))
      return loaded[0]

    feats = cached_features(task, variant, run, data, model)
    maps = cached_maps(task, variant, data, model)
    fresh["probes"] += probe_rows(task, variant, feats, data, states)
    fresh["distance"] += distance_rows(task, variant, feats, data)
    fresh["jaccard"] += jaccard_rows(task, variant, maps, data)
    print(f"{task} {variant}: done", flush=True)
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


__all__ = ["analyse", "features", "fit_probe", "load_student", "raw_paths"]
