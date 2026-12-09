from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.distance import cosine_distance
from vbrl.analysis.feature_analysis import BATCH, load_student, state_partners
from vbrl.analysis.feature_summary import CI, _paired_ratio
from vbrl.analysis.plot_style import ANALYSIS, RESULTS, TASKS
from vbrl.analysis.stats import bootstrap_mean

OUT = RESULTS / "features" / "mechanism"
SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
ONE_SIDED = (1.0, 2.0)
# Grows the twin's foreground so the ~1 cm calibration offset of the real gripper
# leaves no real arm pixels on the rendered background.
DILATION_PX = 3
COMPOSITES_SHOWN = 6
COMPOSITE_SEED = 0


def blur(images: Any, sigma: float) -> Any:
  # Gaussian low-pass at the 224 px policy input, back to uint8 as the encoder
  # receives it.
  import torch
  from torchvision.transforms.functional import gaussian_blur

  if sigma == 0:
    return images
  size = 2 * math.ceil(3 * sigma) + 1
  x = torch.as_tensor(images, device="cuda:0").float()
  return gaussian_blur(x, [size, size], [sigma, sigma]).round().clamp(0, 255).byte()


FOREGROUND = ("robot_masks", "object_masks", "goal_masks")


def dilate(masks: Any, pixels: int) -> Any:
  import cv2

  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1,) * 2)
  return np.stack([cv2.dilate(m.astype(np.uint8), kernel) > 0 for m in masks])


def foreground(
  data: dict, dilation: int = DILATION_PX, keys: tuple[str, ...] = FOREGROUND
) -> Any:
  # By default the whole arm and gripper, the object and the goal marker, from the
  # twin.
  masks = np.logical_or.reduce([data[k] for k in keys])
  return dilate(masks, dilation)


def composite(inside: Any, outside: Any, mask: Any) -> Any:
  return np.where(mask[:, None], inside, outside)


def _features(model: Any, images: Any, transform: Any = None) -> Any:
  import torch

  encoder, out = model.cnns["camera"], []
  with torch.no_grad():
    for start in range(0, len(images), BATCH):
      batch = images[start : start + BATCH]
      batch = transform(batch) if transform else batch
      batch = torch.as_tensor(batch, device="cuda:0")
      out.append(encoder(batch).float().cpu().numpy())
  return np.concatenate(out)


def condition_features(
  task: str, cache: str, stamp: str, makers: dict[str, Any], force: bool
) -> dict[str, dict[str, Any]]:
  # Features of every deployed variant for each image set a maker builds, the image
  # sets built once and shared by all variants; cached per variant.
  from vbrl.analysis.behavior import deployed

  variants = deployed(task)
  paths = {
    v: ANALYSIS / task / "mechanism" / f"{v}_{cache}.npz" for v in variants
  }
  out: dict[str, dict[str, Any]] = {}
  for variant, path in paths.items():
    if path.is_file() and not force:
      stored = dict(np.load(path))
      if (
        str(stored.pop("run")) == variants[variant]
        and str(stored.pop("images")) == stamp
        and set(stored) == set(makers)
      ):
        out[variant] = stored
  missing = [v for v in variants if v not in out]
  if not missing:
    return out
  models = {v: load_student(task, v, variants[v]) for v in missing}
  feats: dict[str, dict[str, Any]] = {v: {} for v in missing}
  for name, make in makers.items():
    images = make()
    for variant, model in models.items():
      feats[variant][name] = _features(model, images)
    print(f"{task} {cache} {name}: done", flush=True)
  for variant in missing:
    paths[variant].parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
      paths[variant], run=variants[variant], images=stamp, **feats[variant]
    )
    out[variant] = feats[variant]
  return out


def reference(task: str) -> dict[str, Any]:
  # The stored twin and real features and D_state, the normalizer of every check.
  from vbrl.analysis.behavior import deployed

  trials = np.load(folder(task) / "real.npz")["trial"].astype(str)
  partner = state_partners(trials)
  out = {}
  for variant in deployed(task):
    cached = np.load(ANALYSIS / task / "features" / f"{variant}.npz")
    twin = cached["real_sim"]
    out[variant] = {
      "twin": twin,
      "real": cached["real"],
      "d_state": cosine_distance(twin, twin[partner]),
      "d_real": cosine_distance(cached["real"], twin),
    }
  return out


def conditions(real: Any, twin: Any, mask: Any) -> dict[str, tuple[Any, Any]]:
  sets: dict[str, tuple[Any, Any]] = {}
  for sigma in SIGMAS:
    sets[f"real_blur{sigma:g}"] = (real, sigma)
    sets[f"twin_blur{sigma:g}"] = (twin, sigma)
  sets["composite_a"] = (composite(real, twin, mask), 0.0)
  sets["composite_b"] = (composite(twin, real, mask), 0.0)
  return sets


def _fingerprint(data: dict) -> str:
  import hashlib

  digest = hashlib.sha1()
  for name in ("real", "real_sim"):
    images = data[name]["obs_camera"]
    digest.update(np.ascontiguousarray(images[:: max(len(images) // 64, 1)]).tobytes())
  return digest.hexdigest()


def cached(task: str, variant: str, run: str, data: dict, mask: Any) -> dict:
  path = ANALYSIS / task / "mechanism" / f"{variant}.npz"
  stamp = f"{_fingerprint(data)}-{DILATION_PX}"
  if path.is_file():
    stored = dict(np.load(path))
    if str(stored["run"]) == run and str(stored["images"]) == stamp:
      return stored
  model = load_student(task, variant, run)
  out = {
    name: _features(model, images, (lambda b, s=sigma: blur(b, s)) if sigma else None)
    for name, (images, sigma) in conditions(
      data["real"]["obs_camera"], data["real_sim"]["obs_camera"], mask
    ).items()
  }
  # Unblurred, unchanged images must give the features the analysis cached.
  reference = np.load(ANALYSIS / task / "features" / f"{variant}.npz")
  for name, key in (("real_blur0", "real"), ("twin_blur0", "real_sim")):
    gap = np.abs(out[name] - reference[key]).max()
    if gap > 1e-4 * max(np.abs(reference[key]).max(), 1.0):
      raise RuntimeError(f"{task} {variant}: sigma 0 differs from {key} by {gap}.")
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, run=run, images=stamp, **out)
  return out


def _row(task: str, variant: str, measure: str, values: Any, trials: Any) -> dict:
  mean, low, high = bootstrap_mean(values, trials)
  return {
    "task": task,
    "variant": variant,
    "measure": measure,
    "mean": mean,
    "ci_low": low,
    "ci_high": high,
    "pairs": len(values),
    "trials": len(set(trials)),
    "interval": CI,
  }


def _ratio_row(
  task: str, variant: str, measure: str, a: Any, b: Any, trials: Any
) -> dict:
  mean, low, high = _paired_ratio(a, b, trials)
  return {
    "task": task,
    "variant": variant,
    "measure": measure,
    "mean": mean,
    "ci_low": low,
    "ci_high": high,
    "pairs": len(a),
    "trials": len(set(trials)),
    "interval": CI + ", trials resampled for numerator and D_state together",
  }


def blur_rows(task: str, variant: str, feats: dict, trials: Any) -> list[dict]:
  partner = state_partners(trials)
  rows = []

  def add(condition: str, sigma: float, real: Any, twin: Any) -> None:
    d_real = cosine_distance(real, twin)
    d_state = cosine_distance(twin, twin[partner])
    for row in (
      _row(task, variant, "D_real", d_real, trials),
      _row(task, variant, "D_state", d_state, trials),
      _ratio_row(task, variant, "r_real", d_real, d_state, trials),
    ):
      rows.append({"condition": condition, "sigma": sigma, **row})

  for sigma in SIGMAS:
    add("both", sigma, feats[f"real_blur{sigma:g}"], feats[f"twin_blur{sigma:g}"])
  # One side blurred; D_state from the twins as fed.
  for sigma in ONE_SIDED:
    add("real_only", sigma, feats[f"real_blur{sigma:g}"], feats["twin_blur0"])
    add("twin_only", sigma, feats["real_blur0"], feats[f"twin_blur{sigma:g}"])
  return rows


def background_rows(task: str, variant: str, feats: dict, trials: Any) -> list[dict]:
  real, twin = feats["real_blur0"], feats["twin_blur0"]
  a, b = feats["composite_a"], feats["composite_b"]
  d_state = cosine_distance(twin, twin[state_partners(trials)])
  parts = {
    "D_real": cosine_distance(real, twin),
    # Composite A: real foreground on the rendered background.
    "D_foreground": cosine_distance(a, twin),
    "D_background": cosine_distance(real, a),
    # Composite B: rendered foreground on the real background, the reverse check.
    "D_foreground_b": cosine_distance(real, b),
    "D_background_b": cosine_distance(b, twin),
  }
  parts["D_foreground + D_background"] = parts["D_foreground"] + parts["D_background"]
  rows = [_row(task, variant, "D_state", d_state, trials)]
  for name, values in parts.items():
    rows.append(_row(task, variant, name, values, trials))
    rows.append(_ratio_row(task, variant, f"{name} / D_state", values, d_state, trials))
  for name in ("D_foreground", "D_background"):
    share = _ratio_row(
      task, variant, f"{name} / D_real", parts[name], parts["D_real"], trials
    )
    rows.append(share)
  return rows


def composite_sheet(task: str, data: dict, mask: Any) -> Path:
  import cv2
  from PIL import Image

  real, twin = data["real"]["obs_camera"], data["real_sim"]["obs_camera"]
  rng = np.random.default_rng(COMPOSITE_SEED)
  pick = np.sort(rng.choice(len(real), min(COMPOSITES_SHOWN, len(real)), False))
  rows = []
  for k in pick:
    m = mask[k][None]
    a = np.where(m, real[k], twin[k])
    b = np.where(m, twin[k], real[k])
    outline = real[k].copy()
    edge = cv2.morphologyEx(
      mask[k].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2))
    )
    outline[:, edge > 0] = np.array([255, 0, 255])[:, None]
    rows.append(np.concatenate([real[k], twin[k], outline, a, b], 2).transpose(1, 2, 0))
  path = OUT / f"composites_{task}.png"
  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(np.concatenate(rows, 0)).save(path)
  return path


def analyse(task: str, force: bool) -> list[Path]:
  from vbrl.analysis.behavior import deployed

  paths = {kind: OUT / f"{kind}_{task}.csv" for kind in ("blur", "background")}
  if all(p.is_file() for p in paths.values()) and not force:
    return []
  root = folder(task)
  data = {name: dict(np.load(root / f"{name}.npz")) for name in ("real", "real_sim")}
  mask = foreground(data["real_sim"])
  trials = data["real"]["trial"].astype(str)
  rows: dict[str, list] = {kind: [] for kind in paths}
  for variant, run in deployed(task).items():
    feats = cached(task, variant, run, data, mask)
    rows["blur"] += blur_rows(task, variant, feats, trials)
    rows["background"] += background_rows(task, variant, feats, trials)
    print(f"{task} {variant}: done", flush=True)
  for row in rows["background"]:
    row["dilation_px"] = DILATION_PX
    row["foreground_fraction"] = float(mask.mean())
  written = [write_csv(paths[kind], rows[kind]) for kind in paths]
  return [*written, composite_sheet(task, data, mask)]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Blur test and background swap on the real-sim pairs."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    for path in analyse(task, args.force):
      print(path)


if __name__ == "__main__":
  main()


__all__ = [
  "DILATION_PX",
  "SIGMAS",
  "analyse",
  "blur",
  "composite",
  "dilate",
  "foreground",
]
