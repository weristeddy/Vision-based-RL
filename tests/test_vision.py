from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from vbrl.paths import model_root
from vbrl.vision.model import VisionModel
from vbrl.vision.registry import ARCHITECTURES, ENCODERS, build_encoder

LAYOUT = json.loads((Path(__file__).parent / "checkpoint_layout.json").read_text())

pytestmark = pytest.mark.skipif(
  not model_root().is_dir(), reason="run vbrl-fetch-backbones first"
)


def layout(module: torch.nn.Module) -> str:
  entries = [f"{name}:{tuple(v.shape)}" for name, v in module.state_dict().items()]
  return hashlib.sha256("\n".join(sorted(entries)).encode()).hexdigest()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_architecture(architecture: str) -> None:
  encoder = build_encoder(architecture)
  assert layout(encoder) == LAYOUT[architecture]
  frozen = ENCODERS[ARCHITECTURES[architecture][0]].frozen
  trained = [name for name, p in encoder.named_parameters() if p.requires_grad]
  assert any(name.startswith("adapter") for name in trained)
  assert any(name.startswith("backbone") for name in trained) != frozen


@pytest.mark.gpu
def test_cached_features_give_the_same_actions() -> None:
  images = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
  obs = TensorDict({"actor": torch.randn(2, 5), "camera": images}, 2).to("cuda")
  model = VisionModel(
    obs,
    {"actor": ["actor", "camera"]},
    "actor",
    6,
    hidden_dims=(32,),
    activation="elu",
    cnn_cfg={"architecture": "DinoV2ViTS14-AfaFull6"},
  ).to("cuda")
  cached = model.cache_features(obs)
  assert "camera" not in cached.keys()
  torch.testing.assert_close(model(cached), model(obs), atol=1e-3, rtol=1e-3)
