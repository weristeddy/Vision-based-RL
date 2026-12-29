from __future__ import annotations

from .adapters import AdapterSpec, afa, flatten_relu, global_normalized, svea
from .backbones import compact_vit, dinov2, dinov3, nature_cnn, r3m
from .encoder import EncoderSpec, VisualEncoder

ENCODERS: dict[str, EncoderSpec] = {
  "nature_cnn": EncoderSpec(
    nature_cnn.NatureCnn,
    channels=64,
    grid=24,
    spatial_features=nature_cnn.spatial_features,
    frozen=False,
  ),
  "compact_vit": EncoderSpec(
    compact_vit.CompactVit,
    channels=128,
    grid=14,
    spatial_features=compact_vit.spatial_features,
    global_features=compact_vit.global_features,
    frozen=False,
  ),
  "dinov2_vits14": EncoderSpec(
    dinov2.load,
    channels=384,
    grid=16,
    spatial_features=dinov2.spatial_features,
    global_features=dinov2.global_features,
  ),
  "dinov3_vits16": EncoderSpec(
    dinov3.load,
    channels=384,
    grid=16,
    spatial_features=dinov3.spatial_features,
    global_features=dinov3.global_features,
  ),
  "r3m_resnet50": EncoderSpec(
    r3m.load,
    channels=2048,
    grid=7,
    spatial_features=r3m.layer4_features,
    global_features=r3m.global_features,
    batch_size=256,
  ),
  "r3m_resnet50_layer3": EncoderSpec(
    r3m.load, channels=1024, grid=14, spatial_features=r3m.layer3_features
  ),
}

ADAPTERS: dict[str, AdapterSpec] = {
  "global_normalized": AdapterSpec(global_normalized, spatial=False),
  "svea": AdapterSpec(svea, spatial=False),
  "flatten_relu": AdapterSpec(flatten_relu, spatial=True),
  "afa": AdapterSpec(afa, spatial=True),
}

ARCHITECTURES: dict[str, tuple[str, str]] = {
  "NatureCnn-FlattenRelu": ("nature_cnn", "flatten_relu"),
  "CompactVit-Svea": ("compact_vit", "svea"),
  "DinoV2ViTS14-Global": ("dinov2_vits14", "global_normalized"),
  "DinoV2ViTS14-AfaFull6": ("dinov2_vits14", "afa"),
  "DinoV3ViTS16-Global": ("dinov3_vits16", "global_normalized"),
  "DinoV3ViTS16-AfaFull6": ("dinov3_vits16", "afa"),
  "R3MResNet50-Global": ("r3m_resnet50", "global_normalized"),
  "R3MResNet50-AfaFull32": ("r3m_resnet50", "afa"),
  "R3MResNet50L3-AfaFull16": ("r3m_resnet50_layer3", "afa"),
}


def build_encoder(architecture: str) -> VisualEncoder:
  encoder_name, adapter_name = ARCHITECTURES[architecture]
  spec, adapter = ENCODERS[encoder_name], ADAPTERS[adapter_name]
  if not adapter.spatial and spec.global_features is None:
    raise ValueError(f"{encoder_name} has no global features for {adapter_name}.")
  encoder = VisualEncoder(spec, adapter)
  if encoder.extract is r3m.layer4_features:
    encoder.resnet = encoder.backbone.convnet
  return encoder


__all__ = ["ADAPTERS", "ARCHITECTURES", "ENCODERS", "build_encoder"]
