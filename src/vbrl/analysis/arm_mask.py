from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis.dataset import MIN_PIXELS, folder
from vbrl.analysis.plot_style import ANALYSIS, TASKS

# Segment Anything, prompted with one box per connected part of the twin's arm
# (the wrist camera sees two separate fingers).
MODEL = "facebook/sam-vit-base"
BATCH = 16


def _boxes(mask: Any) -> list[list[float]]:
  import cv2

  count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
  return [
    [float(x), float(y), float(x + w - 1), float(y + h - 1)]
    for x, y, w, h, area in stats[1:count]
    if area >= MIN_PIXELS
  ]


def segment(images: Any, twin_arm: Any) -> Any:
  import torch
  from transformers import SamModel, SamProcessor

  model = SamModel.from_pretrained(MODEL).to("cuda:0").eval()
  processor = SamProcessor.from_pretrained(MODEL)
  out = np.zeros(twin_arm.shape, bool)
  for start in range(0, len(images), BATCH):
    chunk = [image.transpose(1, 2, 0) for image in images[start : start + BATCH]]
    pixels = processor(images=chunk, return_tensors="pt")["pixel_values"].to("cuda:0")
    with torch.no_grad():
      embeddings = model.get_image_embeddings(pixels)
    for i, image in enumerate(chunk):
      boxes = _boxes(twin_arm[start + i])
      if not boxes:
        continue
      inputs = processor(images=image, input_boxes=[boxes], return_tensors="pt").to(
        "cuda:0"
      )
      with torch.no_grad():
        result = model(
          image_embeddings=embeddings[i : i + 1],
          input_boxes=inputs["input_boxes"],
          multimask_output=False,
        )
      masks = processor.image_processor.post_process_masks(
        result.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
      )[0]
      out[start + i] = masks[:, 0].numpy().any(0)
  return out


def arm_masks(task: str) -> Any:
  path = ANALYSIS / task / "mechanism" / "arm_sam.npz"
  real = np.load(folder(task) / "real.npz")
  if path.is_file():
    stored = np.load(path)
    if all(np.array_equal(stored[k], real[k]) for k in ("trial", "step")):
      return stored["masks"]
  twin = np.load(folder(task) / "real_sim.npz")["robot_masks"]
  masks = segment(real["obs_camera"], twin)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    path, masks=masks, trial=real["trial"], step=real["step"], model=MODEL
  )
  return masks


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Real arm masks from Segment Anything.")
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    masks = arm_masks(task)
    print(f"{task}: {len(masks)} arm masks")


if __name__ == "__main__":
  main()


__all__ = ["MODEL", "arm_masks", "segment"]
