from __future__ import annotations

from typing import Any

import numpy as np

RESAMPLES = 1000
SEED = 0
LEVEL = 0.95


def bootstrap_mean(
  values: Any, groups: Any = None, resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[float, float, float]:
  values = np.asarray(values, dtype=float)
  rng = np.random.default_rng(seed)
  if groups is None:
    groups = np.arange(len(values))
  labels, index = np.unique(np.asarray(groups), return_inverse=True)
  sums = np.bincount(index, weights=values, minlength=len(labels))
  counts = np.bincount(index, minlength=len(labels))
  draws = rng.integers(0, len(labels), size=(resamples, len(labels)))
  means = sums[draws].sum(1) / counts[draws].sum(1)
  low, high = np.quantile(means, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
  return float(values.mean()), float(low), float(high)


def spearman(
  x: Any, y: Any, resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[float, float, float, int]:
  from scipy.stats import spearmanr

  x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
  keep = ~(np.isnan(x) | np.isnan(y))
  x, y = x[keep], y[keep]
  if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
    return float("nan"), float("nan"), float("nan"), 0
  rho = float(spearmanr(x, y).statistic)
  rng = np.random.default_rng(seed)
  draws = []
  for _ in range(resamples):
    pick = rng.integers(0, len(x), len(x))
    if np.ptp(x[pick]) > 0 and np.ptp(y[pick]) > 0:
      draws.append(spearmanr(x[pick], y[pick]).statistic)
  low, high = np.quantile(draws, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
  return rho, float(low), float(high), len(draws)


__all__ = ["LEVEL", "RESAMPLES", "bootstrap_mean", "spearman"]
