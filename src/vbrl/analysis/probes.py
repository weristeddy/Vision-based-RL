from __future__ import annotations

from typing import Any

import numpy as np

ALPHA = 1.0
TEST_FRACTION = 0.2
SPLIT_SEED = 0
# Probe targets per task, (positions in metres, angles); the first is the main one.
# Push-T's camera is static, so the image fixes the T's pose in the arm's frame:
# the state a state policy acts on. The wrist camera moves with the arm, so its
# image fixes the cube only relative to the gripper; world x, y is the check.
TARGETS = {
  "push_t": {"object_world": (("x", "y"), ("yaw",))},
  "lift_cube": {
    "cube_gripper": (("x", "y", "z"), ()),
    "cube_world": (("x", "y"), ()),
  },
  "push_chain": {"chain_world": (("x", "y"), ("yaw", "hinge_1", "hinge_2"))},
}
CHAIN = TARGETS["push_chain"]["chain_world"]


def main_target(task: str) -> str:
  return next(iter(TARGETS[task]))


def components(task: str, target: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
  return TARGETS[task][target]


def targets(spec: Any, values: Any) -> Any:
  positions, angles = spec
  values = np.asarray(values, dtype=float)
  a = values[:, len(positions) : len(positions) + len(angles)]
  return np.concatenate([values[:, : len(positions)], np.sin(a), np.cos(a)], axis=1)


def fit(features: Any, values: Any) -> Any:
  from sklearn.linear_model import Ridge
  from sklearn.pipeline import make_pipeline
  from sklearn.preprocessing import StandardScaler

  return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(features, values)


def decode(spec: Any, predicted: Any) -> Any:
  positions, angles = spec
  p, a = len(positions), len(angles)
  yaw = np.arctan2(predicted[:, p : p + a], predicted[:, p + a : p + 2 * a])
  return np.concatenate([predicted[:, :p], yaw], axis=1)


def _reversed(pose: Any) -> Any:
  # The same chain read from the other end: the centre stays, the yaw turns by pi,
  # the hinges swap order and sign.
  return np.concatenate([pose[:, :2], pose[:, 2:3] + np.pi, -pose[:, :2:-1]], axis=1)


def _keypoint_errors(decoded: Any, values: Any) -> tuple[Any, Any]:
  import torch

  from vbrl.analysis.chain import keypoints
  from vbrl.tasks.push_chain.geometry import chain_from_pose

  def points(pose: Any) -> Any:
    return keypoints(chain_from_pose(torch.as_tensor(pose, dtype=torch.float64)))

  predicted = points(decoded)
  return tuple(
    torch.linalg.vector_norm(predicted - points(v), dim=-1).mean(-1).numpy()
    for v in (values, _reversed(values))
  )


def errors(spec: Any, predicted: Any, values: Any) -> dict[str, Any]:
  positions, angles = spec
  p = len(positions)
  values = np.asarray(values, dtype=float)
  decoded = decode(spec, predicted)
  keypoint = None
  if spec == CHAIN:
    # The chain is symmetric (the task's overlap takes the better ordering): score
    # against the ordering of the true chain nearer the prediction.
    forward, backward = _keypoint_errors(decoded, values)
    values = np.where((backward < forward)[:, None], _reversed(values), values)
    keypoint = 1000 * np.minimum(forward, backward)
  out = {
    f"{name}_error_mm": 1000 * np.abs(decoded[:, i] - values[:, i])
    for i, name in enumerate(positions)
  }
  out["position_error_mm"] = 1000 * np.linalg.norm(
    decoded[:, :p] - values[:, :p], axis=1
  )
  for i, name in enumerate(angles):
    difference = decoded[:, p + i] - values[:, p + i]
    out[f"{name}_error_deg"] = np.degrees(np.abs(np.angle(np.exp(1j * difference))))
  if keypoint is not None:
    out["keypoint_error_mm"] = keypoint
  return out


def split(episodes: Any) -> Any:
  # Held-out episodes, so no episode's frames land on both sides.
  labels = np.unique(episodes)
  rng = np.random.default_rng(SPLIT_SEED)
  test = rng.choice(labels, int(round(len(labels) * TEST_FRACTION)), replace=False)
  return np.isin(episodes, test)


__all__ = [
  "ALPHA",
  "TARGETS",
  "components",
  "decode",
  "errors",
  "fit",
  "main_target",
  "split",
  "targets",
]
