from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.dataset import folder
from vbrl.analysis.plot_style import RESULTS, TASKS

OUT = RESULTS / "features" / "hirescam"
# The Scratch CNN is explained at its last conv layer, the Scratch ViT at its patch
# embedding (a CLS readout leaves the last block's patch tokens without gradient):
# each also at the other end of its depth. None is the layer the analysis uses.
LAYERS = {
  "NatureCnn-FlattenRelu": {
    "conv3 (last)": None,
    "conv1 (first)": lambda backbone: backbone.trunk[1],
  },
  "CompactVit-Svea": {
    "patch embedding (first)": None,
    "last block, attention input": lambda backbone: backbone.blocks[-1].norm1,
    "last block output": lambda backbone: backbone.blocks[-1],
  },
}
IMAGES = (("real_sim", "sim_twin"), ("real", "real"))


def path(task: str) -> Path:
  return OUT / f"jaccard_layers_{task}.csv"


def rows(task: str) -> list[dict]:
  import torch

  from vbrl.analysis.behavior import deployed
  from vbrl.analysis.feature_analysis import hirescam, load_student
  from vbrl.analysis.gradcam import jaccard
  from vbrl.analysis.stats import bootstrap_mean
  from vbrl.vision.architectures import ARCHITECTURES

  data = {name: dict(np.load(folder(task) / f"{name}.npz")) for name, _ in IMAGES}
  masks = torch.as_tensor(data["real_sim"]["masks"])
  trials = data["real"]["trial"].astype(str)
  out = []
  for variant, layers in LAYERS.items():
    model = load_student(task, variant, deployed(task)[variant])
    for layer, choose in layers.items():
      for name, image in IMAGES:
        maps = hirescam(model, data[name], ARCHITECTURES[variant], choose).float()
        values = jaccard(maps, masks).numpy()
        mean, low, high = bootstrap_mean(values, trials)
        out.append(
          {
            "task": task,
            "variant": variant,
            "layer": layer,
            "used_in_analysis": choose is None,
            "image": image,
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
            "pairs": len(values),
            "zero_maps": float((maps.flatten(1).amax(1) == 0).float().mean()),
            "interval": "bootstrap 95% percentile CI over trials, 1000 resamples",
          }
        )
      print(f"{task} {variant} {layer}: done", flush=True)
    del model
    torch.cuda.empty_cache()
  return out


def main(argv: Any = None) -> None:
  from vbrl.analysis.behavior import write_csv

  parser = argparse.ArgumentParser(
    description="HiResCAM Jaccard of the Scratch CNN and ViT at other layers."
  )
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    if path(task).is_file() and not args.force:
      continue
    print(write_csv(path(task), rows(task)))


if __name__ == "__main__":
  main()


__all__ = ["LAYERS", "path", "rows"]
