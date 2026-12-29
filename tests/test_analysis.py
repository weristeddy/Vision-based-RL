from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from tensordict import TensorDict

from vbrl.analysis.feature_distance import cosine_distance, other_trials
from vbrl.analysis.hirescam import action_saliency, jaccard
from vbrl.analysis.linear_probe import LinearProbe, errors, held_out


def test_linear_probe_recovers_a_linearly_encoded_pose() -> None:
  rng = np.random.default_rng(0)
  poses = rng.uniform((0.2, -0.2, -np.pi), (0.5, 0.2, np.pi), (600, 3))
  code = np.c_[poses[:, :2], np.sin(poses[:, 2]), np.cos(poses[:, 2])]
  features = code @ rng.normal(size=(4, 16))
  episodes = np.arange(600) // 5
  test = held_out(episodes)
  assert set(episodes[test]).isdisjoint(episodes[~test])
  probe = LinearProbe(features[~test], poses[~test], episodes[~test], positions=2)
  error = errors(probe(features[test]), poses[test], ("x", "y", "yaw"))
  assert error["position_mm"].max() < 1.0
  assert error["yaw_deg"].max() < 1.0


def test_probe_errors_accept_the_chain_read_from_either_end() -> None:
  names = ("x", "y", "yaw", "hinge_1", "hinge_2")
  pose = np.array([[0.3, 0.1, 0.4, 0.5, -0.8]])
  turned = np.array([[0.3, 0.1, 0.4 + np.pi, 0.8, -0.5]])
  for values in errors(turned, pose, names).values():
    np.testing.assert_allclose(values, 0.0, atol=1e-6)


def test_cosine_distance_and_partners() -> None:
  a, b = np.array([[1.0, 0.0], [1.0, 1.0]]), np.array([[0.0, 2.0], [3.0, 3.0]])
  np.testing.assert_allclose(cosine_distance(a, b), [1.0, 0.0], atol=1e-12)
  trials = np.array(["a", "a", "b", "b"])
  assert (trials[other_trials(trials)] != trials).all()


def test_saliency_finds_the_pixels_the_action_depends_on() -> None:
  class Student(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.layer = nn.Identity()
      self.cnns = {"camera": nn.Identity()}
      self.cnns["camera"].frozen = True

    def forward(self, obs: TensorDict) -> torch.Tensor:
      return self.layer(obs["camera"])[..., :8, :8].sum((1, 2, 3))[:, None]

  student = Student()
  obs = TensorDict({"camera": torch.ones(2, 3, 32, 32)}, 2)
  mask = torch.zeros(2, 32, 32, dtype=torch.bool)
  mask[:, :8, :8] = True
  saliency = action_saliency(student, student.layer, obs)
  assert jaccard(saliency, mask).tolist() == [1.0, 1.0]
