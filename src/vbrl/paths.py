from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_MODEL_ROOT = Path("/opt/vbrl-models")


def model_root() -> Path:
  if "VBRL_MODEL_ROOT" in os.environ:
    return Path(os.environ["VBRL_MODEL_ROOT"])
  local = REPO_ROOT / ".models"
  if IMAGE_MODEL_ROOT.is_dir() and not local.is_dir():
    return IMAGE_MODEL_ROOT
  return local


__all__ = ["REPO_ROOT", "model_root"]
