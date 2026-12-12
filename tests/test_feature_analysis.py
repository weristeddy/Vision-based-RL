from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from vbrl.analysis.distance import cosine_distance, ratios  # noqa: E402
from vbrl.analysis.gradcam import jaccard  # noqa: E402
from vbrl.analysis.pairs import EXPOSURE_MS, frame_joints, sim_joints  # noqa: E402
from vbrl.analysis.probes import CHAIN, TARGETS, errors, fit, targets  # noqa: E402


def test_joints_are_read_at_the_moment_the_frame_was_exposed() -> None:
  time = np.arange(5) * 0.05
  trace = {
    "time": time,
    "compute_ms": np.zeros(5),
    "camera_age_ms": np.full(5, 50.0 - EXPOSURE_MS / 2.0),
    "joint_pos": np.repeat(time[:, None], 7, axis=1),
  }
  joints = frame_joints(trace)
  np.testing.assert_allclose(joints[1:, 0], time[:-1])
  assert sim_joints(joints).shape == (5, 8)


def test_probe_targets_encode_angles_and_errors_wrap_them() -> None:
  spec = TARGETS["push_t"]["object_world"]
  states = np.array([[0.3, 0.1, math.pi - 0.01], [0.4, -0.1, 0.2]])
  values = targets(spec, states)
  assert values.shape == (2, 4)
  result = errors(spec, targets(spec, states + [0.0, 0.0, 0.02]), states)
  assert result["position_error_mm"] == pytest.approx(0.0)
  assert result["yaw_error_deg"] == pytest.approx(math.degrees(0.02), abs=1e-6)
  cube = TARGETS["lift_cube"]["cube_world"]
  assert "yaw_error_deg" not in errors(cube, values[:, :2], states)


def test_a_chain_read_from_the_other_end_is_the_same_chain() -> None:
  chain = np.array([[0.35, -0.1, 0.4, 0.7, -1.2]])
  reversed_chain = chain[:, [0, 1, 2, 4, 3]] * [1, 1, 1, -1, -1] + [0, 0, math.pi, 0, 0]
  result = errors(CHAIN, targets(CHAIN, reversed_chain), chain)
  assert result["keypoint_error_mm"] == pytest.approx(0.0, abs=1e-9)
  assert result["yaw_error_deg"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["linear", "knn", "mlp"])
def test_every_probe_recovers_a_linear_state(kind: str) -> None:
  if not torch.cuda.is_available():
    pytest.skip("the probes run on the GPU")
  spec = TARGETS["lift_cube"]["cube_world"]
  rng = np.random.default_rng(0)
  features = rng.normal(size=(2000, 8))
  states = features[:, :2] @ [[0.01, 0], [0, 0.01]]
  groups = np.arange(2000) // 10
  predict, _ = fit(kind, spec, features[:1600], states[:1600], groups[:1600])
  error = errors(spec, predict(features[1600:]), states[1600:])["position_error_mm"]
  baseline = 1000 * np.linalg.norm(states[1600:] - states[:1600].mean(0), axis=1)
  assert error.mean() < 0.5 * baseline.mean()


def test_jaccard_keeps_as_many_top_pixels_as_the_mask_has() -> None:
  maps = torch.zeros(2, 4, 4)
  masks = torch.zeros(2, 4, 4, dtype=torch.bool)
  masks[:, 0, :2] = True
  maps[0, 0, :2] = 1.0
  maps[1, 3, :2] = 1.0
  np.testing.assert_allclose(jaccard(maps, masks).numpy(), [1.0, 0.0])


def test_distance_ratio_is_relative_to_a_state_change() -> None:
  reference = np.array([[1.0, 0.0], [0.0, 1.0]])
  same = reference.copy()
  other = reference[::-1].copy()
  assert cosine_distance(reference, same) == pytest.approx([0.0, 0.0])
  result = ratios(reference, {"same": same, "half": (reference + other) / 2}, other)
  assert result["same"] == pytest.approx(0.0)
  assert 0.0 < result["half"] < 1.0


def test_deleting_the_used_pixels_first_changes_the_action_sooner() -> None:
  from tensordict import TensorDict

  from vbrl.analysis.deletion import deletion_auc

  class Model(torch.nn.Module):
    def forward(self, obs):
      return obs["camera"][:, :, :8, :8].float().mean((1, 2, 3))[:, None]

  images = torch.full((1, 3, 32, 32), 255, dtype=torch.uint8)
  images[:, :, 16:] = 0
  obs = TensorDict({"camera": images}, batch_size=[1])
  used = torch.zeros(1, 32, 32)
  used[:, :8, :8] = 1.0
  unused = torch.zeros(1, 32, 32)
  unused[:, 24:, 24:] = 1.0
  assert float(deletion_auc(Model(), obs, used)) > float(
    deletion_auc(Model(), obs, unused)
  )
