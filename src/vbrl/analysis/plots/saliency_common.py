from __future__ import annotations

from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style

OVERLAY_ALPHA = 0.6
SALIENCY_CMAP = "inferno"
# Each variant's maps share one scale: the 99th percentile of the maps shown.
PERCENTILE = 99.0


def load(task: str) -> tuple[dict, dict]:
  root = style.ANALYSIS / task / "hirescam"
  pairs = dict(np.load(root / "pairs.npz")) if (root / "pairs.npz").is_file() else {}
  maps = {
    path.stem: dict(np.load(path))
    for path in root.glob("*.npz")
    if path.stem != "pairs"
  }
  return pairs, maps


def scale(maps: list[Any]) -> float:
  values = np.concatenate([np.asarray(m, dtype=np.float32).ravel() for m in maps])
  return float(max(np.percentile(values, PERCENTILE), 1e-12))


def overlay(image: Any, heat: Any, top: float) -> Any:
  import matplotlib

  image = np.asarray(image)
  if image.shape[0] == 3:
    image = image.transpose(1, 2, 0)
  gray = image.astype(np.float32).mean(-1, keepdims=True) / 255.0
  heat = np.clip(np.asarray(heat, dtype=np.float32) / top, 0, 1)
  colored = matplotlib.colormaps[SALIENCY_CMAP](heat)[..., :3]
  weight = OVERLAY_ALPHA * heat[..., None]
  return (1 - weight) * gray + weight * colored


def blank(axis: Any) -> None:
  axis.set_xticks([])
  axis.set_yticks([])
  for spine in axis.spines.values():
    spine.set_visible(False)


__all__ = ["SALIENCY_CMAP", "blank", "load", "overlay", "scale"]
