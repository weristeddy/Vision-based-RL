from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import REAL_RESULTS, write_csv
from vbrl.analysis.plots.common import output, real
from vbrl.analysis.plots.table_failure_modes import trials as fitted_trials
from vbrl.analysis.real_fits import TASKS as FITTED
from vbrl.analysis.real_fits import path as fits_path

OUTPUT = output("behavior", "fig_real_rollouts")
CAMERA = {"lift_cube": "wrist", "push_t": "external", "push_chain": "external"}
MOMENTS = ("Start", "Middle", "End")
IMAGE_CM = 3.3
LABEL_CM = 4.0
GAP_CM = 0.12


def _score(task: str, trial: dict) -> float:
  # Larger is better: overlap, or the negative final distance.
  if task == "lift_cube":
    return -float(trial["final_distance_m"])
  return float(trial["final_overlap"])


def chosen(task: str) -> list[dict]:
  # A successful Scratch ViT trial (its best), a typical Scratch CNN failure (the
  # median failure), and on Chain Pushing the trial that lost most of its overlap.
  rows = real(task)
  vit = [r for r in rows if r["variant"] == "CompactVit-Svea"]
  wins = [r for r in vit if r["success"] == "True"]
  best = max(wins or vit, key=lambda r: _score(task, r))
  fails = sorted(
    (
      r
      for r in rows
      if r["variant"] == "NatureCnn-FlattenRelu" and r["success"] != "True"
    ),
    key=lambda r: _score(task, r),
  )
  out = [
    {
      **best,
      "role": "Scratch ViT, success" if wins else "Scratch ViT, best (no success)",
    },
    {**fails[len(fails) // 2], "role": "Scratch CNN, typical failure"},
  ]
  if task == "push_chain":
    fitted = {t["trial"]: t for t in fitted_trials(task)}
    lost = max(
      rows, key=lambda r: fitted[r["trial"]]["max_overlap"] - float(r["final_overlap"])
    )
    out.append(
      {**lost, "role": f"{style.VARIANTS[lost['variant']].name}, progress lost"}
    )
  if task != "lift_cube":
    fitted = {t["trial"]: t for t in fitted_trials(task)}
    for r in out:
      r["max_overlap"] = fitted[r["trial"]]["max_overlap"]
  return out


def _frames(task: str, trial: str) -> tuple[list[Any], list[int]]:
  frames = np.load(REAL_RESULTS / task / trial / "trace.npz")[f"{CAMERA[task]}_frames"]
  steps = [0, len(frames) // 2, len(frames) - 1]
  return [frames[s] for s in steps], steps


def _caption(task: str, trial: dict) -> str:
  if task == "lift_cube":
    outcome = f"final distance {100 * float(trial['final_distance_m']):.1f} cm"
  else:
    outcome = (
      f"overlap max. {100 * trial['max_overlap']:.0f} %, "
      f"final {100 * float(trial['final_overlap']):.0f} %"
    )
  return f"{style.TASKS[task].name}\n{trial['role']}\n{outcome}"


def plot() -> Any:
  if not all(fits_path(task).is_file() for task in FITTED):
    return None
  plt = style.setup()
  shown = [(task, t) for task in style.TASKS for t in chosen(task)]
  width = LABEL_CM + len(MOMENTS) * (IMAGE_CM + GAP_CM)
  height = len(shown) * (IMAGE_CM + GAP_CM) + 0.5
  figure = plt.figure(figsize=(width * style.CM, height * style.CM))
  table = []
  for i, (task, trial) in enumerate(shown):
    images, steps = _frames(task, trial["trial"])
    bottom = height - 0.5 - (i + 1) * (IMAGE_CM + GAP_CM)
    for j, image in enumerate(images):
      left = LABEL_CM + j * (IMAGE_CM + GAP_CM)
      axis = figure.add_axes(
        (left / width, bottom / height, IMAGE_CM / width, IMAGE_CM / height)
      )
      axis.imshow(image)
      axis.set_xticks([])
      axis.set_yticks([])
      for spine in axis.spines.values():
        spine.set_visible(False)
      if i == 0:
        axis.set_title(MOMENTS[j], fontsize=style.TICK_SIZE, pad=2)
      if j == 0:
        axis.text(
          -0.06,
          0.5,
          _caption(task, trial),
          transform=axis.transAxes,
          ha="right",
          va="center",
          fontsize=style.TICK_SIZE,
        )
    table.append(
      {
        "task": task,
        "role": trial["role"],
        "variant": trial["variant"],
        "trial": trial["trial"],
        "camera": CAMERA[task],
        "steps": " ".join(map(str, steps)),
        "success": trial["success"],
        "final_overlap": trial.get("final_overlap", ""),
        "max_overlap": trial.get("max_overlap", ""),
        "final_distance_m": trial["final_distance_m"],
      }
    )
  write_csv(OUTPUT.with_suffix(".csv"), table)
  return style.save(figure, OUTPUT)


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Real rollouts, start, middle and end."
  ).parse_args(argv)
  print(plot())


if __name__ == "__main__":
  main()
