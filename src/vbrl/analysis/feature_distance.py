from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro

from vbrl.analysis.common import COLORS, INK, architecture, encode, load_student
from vbrl.runtime import default_device


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  lengths = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
  return 1.0 - (a * b).sum(axis=1) / lengths


def other_trials(trials: np.ndarray) -> np.ndarray:
  rng = np.random.default_rng(0)
  return np.array([rng.choice(np.flatnonzero(trials != trial)) for trial in trials])


def plot(ratios: pd.Series, path: Path) -> None:
  size = (6.0, 0.35 * len(ratios) + 0.9)
  figure, axis = plt.subplots(figsize=size, layout="constrained")
  colors = [COLORS.get(name, INK) for name in ratios.index]
  bars = axis.barh(ratios.index, ratios, height=0.6, color=colors)
  axis.bar_label(bars, fmt="%.2f", padding=4, color=INK)
  axis.axvline(1.0, color=INK, lw=1.0, ls="--")
  axis.set_xlabel("Distance real to twin / distance between states")
  axis.margins(x=0.12)
  axis.invert_yaxis()
  axis.spines[["top", "right"]].set_visible(False)
  figure.savefig(path, dpi=200)


def main(
  data: Path,
  policies: tuple[tuple[str, str], ...],
  out: Path = Path("artifacts/analysis/feature_distance"),
  device: str = default_device(),
) -> None:
  pairs = np.load(data / "pairs.npz")
  real_images, sim_images, trials = pairs["real"], pairs["sim"], pairs["trial"]
  other = other_trials(trials)

  rows = []
  for task_id, run in policies:
    student = load_student(task_id, run, device)
    real, sim = (encode(student, i, device) for i in (real_images, sim_images))
    rows.append(
      pd.DataFrame(
        {
          "architecture": architecture(task_id),
          "trial": trials,
          "step": pairs["step"],
          "real_to_twin": cosine_distance(real, sim),
          "between_states": cosine_distance(sim, sim[other]),
        }
      )
    )

  results = pd.concat(rows, ignore_index=True)
  out.parent.mkdir(parents=True, exist_ok=True)
  results.to_csv(out.with_suffix(".csv"), index=False)
  means = results.groupby("architecture", sort=False)[
    ["real_to_twin", "between_states"]
  ]
  summary = means.mean()
  summary["ratio"] = summary["real_to_twin"] / summary["between_states"]
  plot(summary["ratio"], out.with_suffix(".png"))
  print(summary.round(3))


if __name__ == "__main__":
  tyro.cli(main)
