from __future__ import annotations

from typing import Any

import numpy as np

PROBES = ("linear", "knn", "mlp")
SETTING = {"linear": "alpha", "knn": "k", "mlp": "epochs"}
ALPHAS = tuple(10.0**k for k in range(-1, 6))
NEIGHBORS = (1, 2, 5, 10, 20, 50)
FOLDS = 5
HIDDEN = 256
LEARNING_RATE = 1e-3
BATCH = 256
PATIENCE = 20
MAX_EPOCHS = 500
VALIDATION_FRACTION = 0.1
CHUNK = 4096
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
  "push_chain": {
    "chain_world": (("x", "y"), ("yaw", "hinge_1", "hinge_2")),
    "goal_world": (("x", "y"), ("yaw", "hinge_1", "hinge_2")),
  },
}
CHAIN = TARGETS["push_chain"]["chain_world"]
# The task-relevant state a policy reads from its image: Chain Pushing's goal is
# given only by the outline, the other tasks' goals as a vector.
STATE_TARGETS = {
  "push_t": ("object_world",),
  "lift_cube": ("cube_gripper",),
  "push_chain": ("chain_world", "goal_world"),
}
# Every state and pair has the object in view; these targets also need their part
# (at least MIN_PIXELS of the mask) and are fitted and scored on that subset.
IN_VIEW = {"goal_world": "goal_masks"}


def main_target(task: str) -> str:
  return next(iter(TARGETS[task]))


def components(task: str, target: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
  return TARGETS[task][target]


def targets(spec: Any, values: Any) -> Any:
  positions, angles = spec
  values = np.asarray(values, dtype=float)
  a = values[:, len(positions) : len(positions) + len(angles)]
  return np.concatenate([values[:, : len(positions)], np.sin(a), np.cos(a)], axis=1)


def _folds(groups: Any, device: Any) -> list:
  import torch
  from sklearn.model_selection import GroupKFold

  return [
    tuple(torch.as_tensor(i, device=device) for i in pair)
    for pair in GroupKFold(FOLDS).split(groups, groups=groups)
  ]


class _Standard:
  def __init__(self, x: Any) -> None:
    self.mean, self.std = x.mean(0), x.std(0).clamp(min=1e-8)

  def __call__(self, v: Any) -> Any:
    return (v - self.mean) / self.std

  def inverse(self, v: Any) -> Any:
    return v * self.std + self.mean


def _ridge_all(x: Any, y: Any, options: tuple) -> list:
  import torch

  scale_x, scale_y = _Standard(x), _Standard(y)
  xs = scale_x(x).double()
  gram, cross = xs.T @ xs, xs.T @ scale_y(y).double()
  eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
  weights = [torch.linalg.solve(gram + a * eye, cross).to(x.dtype) for a in options]
  return [lambda v, w=w: scale_y.inverse(scale_x(v) @ w) for w in weights]


def _knn(x: Any, y: Any, most: int) -> Any:
  import torch

  scale_x = _Standard(x)
  xs = scale_x(x)

  def predict(v: Any, k: int) -> Any:
    out = []
    for part in scale_x(v).split(CHUNK):
      distance, index = torch.cdist(part, xs).topk(most, largest=False)
      weight = 1.0 / distance[:, :k].clamp(min=1e-8)
      out.append((weight[..., None] * y[index[:, :k]]).sum(1) / weight.sum(1, True))
    return torch.cat(out)

  return predict


def _mlp(x: Any, y: Any, groups: Any) -> Any:
  import torch

  torch.manual_seed(SPLIT_SEED)
  hold = torch.as_tensor(split(groups, VALIDATION_FRACTION), device=x.device)
  scale_x, scale_y = _Standard(x[~hold]), _Standard(y[~hold])
  xs, ys = scale_x(x), scale_y(y)
  net = torch.nn.Sequential(
    torch.nn.Linear(x.shape[1], HIDDEN),
    torch.nn.ReLU(),
    torch.nn.Linear(HIDDEN, y.shape[1]),
  ).to(x.device, x.dtype)
  optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
  train = torch.nonzero(~hold)[:, 0]
  best, state, waited, epoch, epochs = float("inf"), None, 0, 0, 0
  while waited < PATIENCE and epoch < MAX_EPOCHS:
    epoch += 1
    for batch in train[torch.randperm(len(train), device=x.device)].split(BATCH):
      optimizer.zero_grad()
      torch.nn.functional.mse_loss(net(xs[batch]), ys[batch]).backward()
      optimizer.step()
    with torch.no_grad():
      loss = torch.nn.functional.mse_loss(net(xs[hold]), ys[hold]).item()
    if loss < best:
      best, waited = loss, 0
      state = {k: v.clone() for k, v in net.state_dict().items()}
      epochs = epoch
    else:
      waited += 1
  net.load_state_dict(state)
  net.eval()
  return lambda v: scale_y.inverse(net(scale_x(v))), epochs


def _score(predicted: Any, truth: Any, scale: Any) -> float:
  return float(((scale(predicted) - scale(truth)) ** 2).mean())


def _cross_validate(x: Any, y: Any, groups: Any, options: tuple, build: Any) -> Any:
  scores = np.zeros(len(options))
  for train, test in _folds(groups, x.device):
    scale = _Standard(y[train])
    for i, predict in enumerate(build(x[train], y[train], options)):
      scores[i] += _score(predict(x[test]), y[test], scale)
  return options[int(np.argmin(scores))]


def _knn_all(x: Any, y: Any, options: tuple) -> list:
  predict = _knn(x, y, max(options))
  return [lambda v, k=k: predict(v, k) for k in options]


def fit(kind: str, spec: Any, features: Any, values: Any, groups: Any) -> tuple:
  # Ridge and kNN pick alpha or k by 5-fold CV over groups (episodes); the MLP
  # stops early on held-out groups. Positions stay inside the training range: a few
  # unfamiliar images were otherwise sent metres away.
  import torch

  x = torch.as_tensor(np.asarray(features), dtype=torch.float32, device="cuda:0")
  y = torch.as_tensor(targets(spec, values), dtype=torch.float32, device=x.device)
  if kind == "linear":
    setting = _cross_validate(x, y, groups, ALPHAS, _ridge_all)
    predict = _ridge_all(x, y, (setting,))[0]
  elif kind == "knn":
    setting = _cross_validate(x, y, groups, NEIGHBORS, _knn_all)
    predict = _knn_all(x, y, (setting,))[0]
  else:
    predict, setting = _mlp(x, y, np.asarray(groups))
  count = len(spec[0])
  values = np.asarray(values, dtype=float)
  low, high = values[:, :count].min(0), values[:, :count].max(0)

  def run(v: Any) -> Any:
    with torch.no_grad():
      out = predict(torch.as_tensor(np.asarray(v), dtype=x.dtype, device=x.device))
    out = out.cpu().numpy()
    out[:, :count] = np.clip(out[:, :count], low, high)
    return out

  return run, setting


def decode(spec: Any, predicted: Any) -> Any:
  positions, angles = spec
  p, a = len(positions), len(angles)
  yaw = np.arctan2(predicted[:, p : p + a], predicted[:, p + a : p + 2 * a])
  return np.concatenate([predicted[:, :p], yaw], axis=1)


def _reversed(pose: Any) -> Any:
  # The same chain read from the other end: the centre stays, the yaw turns by pi,
  # the hinges swap order and sign.
  return np.concatenate([pose[:, :2], pose[:, 2:3] + np.pi, -pose[:, :2:-1]], axis=1)


def canonical(pose: Any) -> Any:
  # The two ends look alike in the image: read every chain from the end that puts
  # the centre link's yaw within +-90 deg, so one image has one label.
  pose = np.asarray(pose, dtype=float)
  return np.where((np.cos(pose[:, 2]) < 0)[:, None], _reversed(pose), pose)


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


def split(groups: Any, fraction: float = TEST_FRACTION) -> Any:
  # Whole groups (episodes) on one side.
  labels = np.unique(groups)
  rng = np.random.default_rng(SPLIT_SEED)
  test = rng.choice(labels, int(round(len(labels) * fraction)), replace=False)
  return np.isin(groups, test)


__all__ = [
  "IN_VIEW",
  "PROBES",
  "SETTING",
  "STATE_TARGETS",
  "TARGETS",
  "canonical",
  "components",
  "decode",
  "errors",
  "fit",
  "main_target",
  "split",
  "targets",
]
