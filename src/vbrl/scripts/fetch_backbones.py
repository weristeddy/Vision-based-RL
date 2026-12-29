from __future__ import annotations

import os
from pathlib import Path

import tyro

from vbrl.paths import model_root
from vbrl.vision.backbones import dinov2, dinov3, r3m


def fetch(directory: tyro.conf.Positional[Path | None] = None, verify: bool = False):
  directory = (directory or model_root()).resolve()
  directory.mkdir(parents=True, exist_ok=True)
  os.environ["VBRL_MODEL_ROOT"] = str(directory)
  for name, backbone in (("DINOv2", dinov2), ("DINOv3", dinov3), ("R3M", r3m)):
    backbone.load(allow_download=not verify)
    print(f"{name} is in {directory}")


def main() -> None:
  tyro.cli(fetch, prog="vbrl-fetch-backbones")


if __name__ == "__main__":
  main()
