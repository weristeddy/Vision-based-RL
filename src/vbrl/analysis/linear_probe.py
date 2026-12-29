from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import tyro
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vbrl.analysis.common import COLORS, INK, architecture, encode, load_student
from vbrl.runtime import default_device
from vbrl.tasks.push_chain.geometry import chain_from_pose, chain_landmarks

POSITIONS = ("x", "y", "z")
ALPHAS = np.logspace(-1, 5, 7)
TEST_FRACTION = 0.2
SETS = {"sim": "o", "sim_twin": "s", "real": "D"}


def as_array(labels: np.ndarray) -> np.ndarray:
  return np.stack([labels[name] for name in labels.dtype.names], axis=1)


def held_out(episodes: np.ndarray) -> np.ndarray:
  names = np.unique(episodes)
  count = round(TEST_FRACTION * len(names))
  test = np.random.default_rng(0).choice(names, count, replace=False)
  return np.isin(episodes, test)


class LinearProbe:
  def __init__(
    self, features: np.ndarray, poses: np.ndarray, episodes: np.ndarray, positions: int
  ) -> None:
    self.positions = positions
    self.low = poses[:, :positions].min(0)
    self.high = poses[:, :positions].max(0)
    angles = poses[:, positions:]
    targets = np.c_[poses[:, :positions], np.sin(angles), np.cos(angles)]
    folds = list(GroupKFold(5).split(features, groups=episodes))
    self.model = make_pipeline(StandardScaler(), RidgeCV(ALPHAS, cv=folds))
    self.model.fit(features, targets)

  def __call__(self, features: np.ndarray) -> np.ndarray:
    output = self.model.predict(features)
    positions = np.clip(output[:, : self.positions], self.low, self.high)
    sines, cosines = np.split(output[:, self.positions :], 2, axis=1)
    return np.c_[positions, np.arctan2(sines, cosines)]


def keypoint_error(predicted: np.ndarray, true: np.ndarray) -> np.ndarray:
  num_links = true.shape[1] - 2
  points, targets = (
    chain_landmarks(chain_from_pose(torch.as_tensor(pose, dtype=torch.float64)))
    for pose in (predicted, true)
  )
  distances = torch.linalg.vector_norm(points - targets, dim=-1)
  return 1000.0 * distances[:, num_links:].mean(-1).numpy()


def errors(
  predicted: np.ndarray, true: np.ndarray, names: tuple[str, ...]
) -> dict[str, np.ndarray]:
  keypoints = {}
  if "hinge_1" in names:
    turned = np.c_[true[:, :2], true[:, 2] + math.pi, -true[:, :2:-1]]
    forward, backward = (keypoint_error(predicted, pose) for pose in (true, turned))
    true = np.where((backward < forward)[:, None], turned, true)
    keypoints = {"keypoint_mm": np.minimum(forward, backward)}
  count = sum(name in POSITIONS for name in names)
  difference = predicted - true
  angles = np.angle(np.exp(1j * difference[:, count:]))
  distance = 1000.0 * np.linalg.norm(difference[:, :count], axis=1)
  return {
    "position_mm": distance,
    **{
      f"{name}_deg": np.degrees(np.abs(angles[:, i]))
      for i, name in enumerate(names[count:])
    },
    **keypoints,
  }


def plot(results: pd.DataFrame, path: Path) -> None:
  columns = [name for name in results if name.endswith(("_mm", "_deg"))]
  means = results.groupby(["architecture", "set"], sort=False)[columns].mean()
  names = list(results["architecture"].unique())
  size = (max(5.5, 2.6 * len(columns) + 2.0), 0.35 * len(names) + 1.3)
  figure, axes = plt.subplots(
    1, len(columns), figsize=size, sharey=True, squeeze=False, layout="constrained"
  )
  for axis, column in zip(axes[0], columns, strict=True):
    for row, name in enumerate(names):
      values, color = means.loc[name][column], COLORS.get(name, INK)
      axis.plot(
        [values.min(), values.max()], [row, row], color=color, lw=1.5, alpha=0.4
      )
      for split, marker in SETS.items():
        face = color if split == "real" else "white"
        axis.plot(values[split], row, marker, color=color, mfc=face, ms=7)
    quantity, unit = column.rsplit("_", 1)
    axis.set_xlabel(f"{quantity.replace('_', ' ').capitalize()} error ({unit})")
    axis.set_xlim(left=0.0)
    axis.grid(axis="x", lw=0.5, alpha=0.4)
    axis.spines[["top", "right"]].set_visible(False)
  axes[0, 0].set_yticks(range(len(names)), names)
  axes[0, 0].set_ylim(len(names) - 0.5, -0.5)
  handles = [
    plt.Line2D([], [], color=INK, marker=m, mfc=INK if s == "real" else "white", ls="")
    for s, m in SETS.items()
  ]
  labels = ["Simulation, held out", "Simulated twin", "Real image"]
  figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
  figure.savefig(path, dpi=200)


def main(
  data: Path,
  policies: tuple[tuple[str, str], ...],
  out: Path = Path("artifacts/analysis/linear_probe"),
  target: str = "object",
  device: str = default_device(),
) -> None:
  train, pairs = np.load(data / "train.npz"), np.load(data / "pairs.npz")
  names = train[target].dtype.names
  positions = sum(name in POSITIONS for name in names)
  poses, pair_poses = as_array(train[target]), as_array(pairs[target])
  seen, pair_seen = np.isfinite(poses[:, 0]), np.isfinite(pair_poses[:, 0])
  episodes = train["episode"]
  test = held_out(episodes)
  images = {name: pairs[name] for name in ("sim", "real")}
  train_images = train["images"]

  rows = []
  for task_id, run in policies:
    student = load_student(task_id, run, device)
    features = encode(student, train_images, device)
    fitted, scored = seen & ~test, seen & test
    probe = LinearProbe(features[fitted], poses[fitted], episodes[fitted], positions)
    ids = {"trial": pairs["trial"][pair_seen], "step": pairs["step"][pair_seen]}
    for split, inputs, truth, index in (
      ("sim", features[scored], poses[scored], {"episode": episodes[scored]}),
      *(
        (
          split,
          encode(student, images[key][pair_seen], device),
          pair_poses[pair_seen],
          ids,
        )
        for split, key in (("sim_twin", "sim"), ("real", "real"))
      ),
    ):
      error = errors(probe(inputs), truth, names)
      labels = {"architecture": architecture(task_id), "set": split}
      rows.append(pd.DataFrame({**labels, **index, **error}))

  results = pd.concat(rows, ignore_index=True)
  out.parent.mkdir(parents=True, exist_ok=True)
  results.to_csv(out.with_suffix(".csv"), index=False)
  plot(results, out.with_suffix(".png"))
  groups = results.drop(columns=["episode", "trial", "step"])
  print(groups.groupby(["architecture", "set"], sort=False).mean().round(1))


if __name__ == "__main__":
  tyro.cli(main)
