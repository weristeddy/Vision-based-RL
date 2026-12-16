from __future__ import annotations

import argparse
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.feature_analysis import _read, raw_paths
from vbrl.analysis.plots.common import output
from vbrl.analysis.stats import bootstrap_mean

OUTPUT = output("features/probes", "table_probe_goal")
TASK, TARGET, PROBE = "push_chain", "goal_world", "linear"
SETS = (("real_sim", "twin"), ("real", "real"))
MEASURES = (
  ("position_error_mm", "Position (mm)"),
  ("yaw_error_deg", r"Yaw ($^\circ$)"),
  ("hinge_error_deg", r"Hinges ($^\circ$)"),
)


def _value(row: dict, measure: str) -> float:
  if measure == "hinge_error_deg":
    return (float(row["hinge_1_error_deg"]) + float(row["hinge_2_error_deg"])) / 2
  return float(row[measure])


def rows() -> list[dict]:
  # The real goals: three shapes, one per goal, each seen in many frames. Over all
  # pairs and per goal; the reference predicts the training states' mean goal.
  raw = [r for r in _read(raw_paths(TASK)["probes"]) if r["target"] == TARGET]
  if not raw:
    return []
  lines = [(PROBE, v) for v in style.variants_for({r["variant"] for r in raw})]
  lines.append(("none", ""))
  goals = sorted({r["trial"].split("/")[0] for r in raw if r["set"] == "real"})
  out = []
  for probe, variant in lines:
    for scope in ("all", *goals):
      row = {
        "task": TASK,
        "target": TARGET,
        "probe": probe,
        "variant": variant or "mean baseline",
        "goal": scope,
      }
      for name, label in SETS:
        if probe == "none":
          mine = [r for r in raw if r["set"] == "mean_baseline"]
          mine = [r for r in mine if r["variant"] == mine[0]["variant"]]
        else:
          mine = [
            r
            for r in raw
            if (r["probe"], r["variant"], r["set"]) == (probe, variant, name)
          ]
        if scope != "all":
          mine = [r for r in mine if r["trial"].split("/")[0] == scope]
        row["pairs"] = len(mine)
        for measure, _ in MEASURES:
          values = [_value(r, measure) for r in mine]
          mean, low, high = bootstrap_mean(values, [r["trial"] for r in mine])
          row[f"{label}_{measure}"] = mean
          row[f"{label}_{measure}_ci_low"] = low
          row[f"{label}_{measure}_ci_high"] = high
      out.append(row)
  return out


VISIBILITY = output("features/probes", "goal_visibility_push_chain")
# The goal's footprint grown by this much takes in the tape around it.
OUTLINE_DILATION_PX = 4


def visibility() -> Any:
  # The rule (as for the object) reads the twin's goal mask; the check counts the
  # real frame's green tape (the rig's chromaticity segmentation) inside the trial's
  # projected goal outline, slightly dilated.
  import numpy as np

  from vbrl.analysis.dataset import MIN_PIXELS, folder
  from vbrl.analysis.mechanism import dilate
  from vbrl.rig.measure import (
    CHROMATICITY_MARGIN,
    MIN_INTENSITY,
    WORKSPACE,
    _fill,
    _placed,
    _rectangle,
    render_goal,
    view_for,
  )

  real = np.load(folder(TASK) / "real.npz")
  images, goals = real["obs_camera"], real["goals"]
  twin = np.load(folder(TASK) / "real_sim.npz")["goal_masks"]
  view = view_for(images[0].transpose(1, 2, 0))
  workspace = np.zeros((view.height, view.width), np.uint8)
  _fill(workspace, view.project(_placed(view, _rectangle(*WORKSPACE), (0, 0, 0), 0.0)))
  outlines = {}
  rows = []
  for k in range(len(images)):
    rgb = images[k].transpose(1, 2, 0).astype(np.float32)
    intensity = rgb.sum(-1)
    green = rgb[..., 1] / np.maximum(intensity, 1.0)
    valid = (workspace > 0) & (intensity > MIN_INTENSITY)
    tape = (green - np.median(green[valid]) > CHROMATICITY_MARGIN) & valid
    key = tuple(goals[k])
    if key not in outlines:
      footprint = render_goal(view, TASK, (*goals[k], 0.0)).astype(bool)
      outlines[key] = dilate(footprint[None], OUTLINE_DILATION_PX)[0]
    real_px = int((tape & outlines[key]).sum())
    twin_px = int(twin[k].sum())
    rows.append(
      {
        "pair": k,
        "trial": str(real["trial"][k]),
        "step": int(real["step"][k]),
        "twin_goal_pixels": twin_px,
        "real_tape_pixels": real_px,
        "twin_visible": twin_px >= MIN_PIXELS,
        "real_visible": real_px >= MIN_PIXELS,
      }
    )
  write_csv(VISIBILITY.with_suffix(".csv"), rows)
  return rows


def build() -> Any:
  table = rows()
  if not table:
    return None
  columns = [(label, m, name) for _, label in SETS for m, name in MEASURES]
  lines = [
    r"\begin{tabular}{llr" + "c" * len(columns) + "}",
    r"\toprule",
    r" & & & \multicolumn{3}{c}{Twin} & \multicolumn{3}{c}{Real} \\",
    r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
    "Variant & Goal & Pairs & " + " & ".join(n for _, _, n in columns) + r" \\",
    r"\midrule",
  ]
  previous = None
  for r in table:
    if previous is not None and previous != r["variant"]:
      lines.append(r"\midrule")
    previous = r["variant"]
    name = (
      "Mean baseline" if r["probe"] == "none" else style.VARIANTS[r["variant"]].name
    )
    cells = " & ".join(f"{r[f'{label}_{m}']:.0f}" for label, m, _ in columns)
    goal = "all" if r["goal"] == "all" else r["goal"].removeprefix("goal")
    lines.append(f"{name} & {goal} & {r['pairs']} & {cells} \\\\")
  lines += [
    r"\bottomrule",
    r"\end{tabular}",
    "% Chain Pushing, goal shape: linear probe on the pairs that show the goal, mean"
    " error over all pairs and per real goal (three shapes); hinges: mean of both."
    " Mean baseline: the training states' mean goal. CIs (bootstrap over trials) in"
    " the CSV.",
    "",
  ]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Chain Pushing goal-shape probe on twins and real frames, per goal."
  ).parse_args(argv)
  print(build())
  checked = visibility()
  disagree = sum(r["twin_visible"] != r["real_visible"] for r in checked)
  print(
    f"goal visibility: twin and real disagree on {disagree} of {len(checked)} pairs"
  )


if __name__ == "__main__":
  main()


__all__ = ["build", "rows"]
