from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tyro
from tensordict import TensorDict

from vbrl.analysis.common import architecture, load_student
from vbrl.runtime import default_device
from vbrl.vision.model import VisionModel
from vbrl.vision.registry import ARCHITECTURES

BATCH_SIZE = 16


def saliency_layer(backbone: nn.Module, name: str) -> nn.Module:
  encoder, adapter = ARCHITECTURES[name]
  if encoder == "nature_cnn":
    return backbone
  if encoder.startswith("r3m"):
    resnet = backbone.convnet
    return resnet.layer3 if encoder.endswith("layer3") else resnet.layer4
  if encoder == "dinov2_vits14":
    return backbone.encoder.layer[-1] if adapter == "afa" else backbone.embeddings
  return backbone.blocks[-1] if adapter == "afa" else backbone.patch_embed


def as_grid(activation: torch.Tensor) -> torch.Tensor:
  if activation.ndim == 4:
    return activation
  side = math.isqrt(activation.shape[1])
  return activation[:, -(side**2) :].mT.unflatten(2, (side, side))


def action_saliency(
  student: VisionModel, layer: nn.Module, obs: TensorDict
) -> torch.Tensor:
  captured = []

  def capture(_module: nn.Module, _inputs: Any, output: Any) -> Any:
    rest = output[1:] if isinstance(output, tuple) else None
    activation = output if rest is None else output[0]
    captured.append(activation.detach().float().requires_grad_())
    return captured[0] if rest is None else (captured[0], *rest)

  encoder = student.cnns["camera"]
  frozen, encoder.frozen = encoder.frozen, False
  handle = layer.register_forward_hook(capture)
  actions = student(obs)
  handle.remove()
  encoder.frozen = frozen

  maps = []
  for action in actions.unbind(1):
    (gradient,) = torch.autograd.grad(action.sum(), captured, retain_graph=True)
    product = as_grid(gradient) * as_grid(captured[0])
    maps.append(product.sum(1, keepdim=True).abs())
  size = obs["camera"].shape[-2:]
  saliency = torch.stack(maps).mean(0)
  return nn.functional.interpolate(saliency, size, mode="bilinear")[:, 0].detach()


def jaccard(saliency: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  saliency, mask = saliency.flatten(1), mask.flatten(1)
  ranks = saliency.argsort(1, descending=True).argsort(1)
  salient = ranks < mask.sum(1, keepdim=True)
  return (salient & mask).sum(1) / (salient | mask).sum(1)


def plot(
  maps: dict[str, list[np.ndarray]], images: list[np.ndarray], path: Path
) -> None:
  titles = ("Simulated twin", "Real image")
  size = (4.4, 2.15 * (len(maps) + 1))
  figure, axes = plt.subplots(len(maps) + 1, 2, figsize=size, layout="constrained")
  for column, title in enumerate(titles):
    axes[0, column].set_title(title)
    for axis in axes[:, column]:
      axis.imshow(images[column])
      axis.set_xticks([])
      axis.set_yticks([])
    for axis, (name, pair) in zip(axes[1:, column], maps.items(), strict=True):
      axis.imshow(pair[column] / max(m.max() for m in pair), cmap="jet", alpha=0.5)
      axes[1 + list(maps).index(name), 0].set_ylabel(name, fontsize=8)
  axes[0, 0].set_ylabel("Image", fontsize=8)
  figure.savefig(path, dpi=200)


def main(
  data: Path,
  policies: tuple[tuple[str, str], ...],
  out: Path = Path("artifacts/analysis/hirescam"),
  show: int = 0,
  device: str = default_device(),
) -> None:
  pairs = np.load(data / "pairs.npz")
  images = {name: pairs[name] for name in ("sim", "real")}
  actor, mask = (torch.from_numpy(pairs[name]) for name in ("actor", "mask"))

  rows, maps = [], {}
  for task_id, run in policies:
    name = architecture(task_id)
    student = load_student(task_id, run, device)
    layer = saliency_layer(student.cnns["camera"].backbone, name)
    scores, maps[name] = {}, []
    for source, camera in images.items():
      obs = TensorDict({"actor": actor, "camera": torch.from_numpy(camera)}, len(actor))
      saliency = torch.cat(
        [
          action_saliency(student, layer, batch.to(device)).cpu()
          for batch in obs.split(BATCH_SIZE)
        ]
      )
      scores[f"jaccard_{source}"] = jaccard(saliency, mask)
      maps[name].append(saliency[show].numpy())
    ids = {"trial": pairs["trial"], "step": pairs["step"]}
    rows.append(pd.DataFrame({"architecture": name, **ids, **scores}))

  results = pd.concat(rows, ignore_index=True)
  out.parent.mkdir(parents=True, exist_ok=True)
  results.to_csv(out.with_suffix(".csv"), index=False)
  shown = [camera[show].transpose(1, 2, 0) for camera in images.values()]
  plot(maps, shown, out.with_suffix(".png"))
  columns = ["jaccard_sim", "jaccard_real"]
  print(results.groupby("architecture", sort=False)[columns].mean().round(3))


if __name__ == "__main__":
  tyro.cli(main)
