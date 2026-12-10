from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import (
  FEATURE_TASKS,
  MAIN_MEASURE,
  pick,
  summary,
)
from vbrl.analysis.probes import main_target

OUTPUT = output("features", "fig_features")
# About 60 % of a page's text height.
HEIGHT_CM = {3: 14.5, 2: 10.0}
PROBE = "linear"
ROWS = ("probe", "distance", "jaccard")
TITLES = {
  "probe": "Probe error (cm)",
  "distance": r"Feature distance $r_\mathrm{real}$",
  "jaccard": "Jaccard index",
}
GUIDE = {"color": "#8a8984", "lw": 0.7, "ls": (0, (4, 2.5)), "zorder": 2.5}
DISTANCE_LIMIT = 2.4
PROBE_STEP = 5


def _interval(row: dict, scale: float = 1.0) -> tuple[float, float, float]:
  return tuple(float(row[k]) * scale for k in ("mean", "ci_low", "ci_high"))


def pair_markers(axis: Any, x: int, color: str, twin: tuple, real: tuple) -> None:
  for (mean, low, high), face, order in ((twin, "white", 4), (real, color, 3)):
    axis.errorbar(
      x,
      mean,
      yerr=[[mean - low], [high - mean]],
      fmt="o",
      ms=4.5,
      mfc=face,
      mec=color,
      mew=1.2,
      ecolor=color,
      elinewidth=0.8,
      capsize=2,
      capthick=0.7,
      zorder=order,
    )
  axis.plot([x, x], [twin[0], real[0]], color=color, lw=1.0, zorder=2)


def probe(axis: Any, task: str, variants: list[str]) -> list[dict]:
  rows = [
    r
    for r in summary(task, "probes")
    if r.get("target") == main_target(task) and r["probe"] == PROBE
  ]
  baseline = pick(rows, set="mean_baseline", measure=MAIN_MEASURE)
  out = []
  for x, variant in enumerate(variants):
    twin, real = (
      pick(rows, variant=variant, set=s, measure=MAIN_MEASURE)
      for s in ("sim_twin", "real")
    )
    if twin is None or real is None:
      continue
    twin, real = _interval(twin, 0.1), _interval(real, 0.1)
    pair_markers(axis, x, style.VARIANTS[variant].color, twin, real)
    out.append(_row(task, variant, "probe_position_error_cm", twin, real))
  if baseline is not None:
    axis.axhline(float(baseline["mean"]) / 10, **GUIDE)
    out.append(
      {
        "task": task,
        "variant": "mean baseline",
        "measure": "probe_position_error_cm",
        "real": float(baseline["mean"]) / 10,
      }
    )
  axis.set_ylim(bottom=0)
  return out


def distance(axis: Any, task: str, variants: list[str]) -> list[dict]:
  rows = summary(task, "distance")
  out = []
  for x, variant in enumerate(variants):
    found = pick(rows, variant=variant, measure="r_real")
    if found is None:
      continue
    mean, low, high = _interval(found)
    axis.bar(
      x,
      mean,
      0.7,
      color=style.VARIANTS[variant].color,
      lw=0,
      yerr=[[mean - low], [high - mean]],
      error_kw={"elinewidth": 0.7, "capsize": 1.5, "capthick": 0.7},
    )
    out.append(
      {
        "task": task,
        "variant": variant,
        "measure": "r_real",
        "real": mean,
        "real_ci_low": low,
        "real_ci_high": high,
      }
    )
  axis.axhline(1, **GUIDE)
  return out


def jaccard(axis: Any, task: str, variants: list[str]) -> list[dict]:
  rows = summary(task, "jaccard")
  out = []
  for x, variant in enumerate(variants):
    twin, real = (pick(rows, variant=variant, image=i) for i in ("sim_twin", "real"))
    if twin is None or real is None:
      continue
    twin, real = _interval(twin), _interval(real)
    pair_markers(axis, x, style.VARIANTS[variant].color, twin, real)
    out.append(_row(task, variant, "jaccard", twin, real))
  return out


def _row(task: str, variant: str, measure: str, twin: tuple, real: tuple) -> dict:
  return {
    "task": task,
    "variant": variant,
    "measure": measure,
    "twin": twin[0],
    "twin_ci_low": twin[1],
    "twin_ci_high": twin[2],
    "real": real[0],
    "real_ci_low": real[1],
    "real_ci_high": real[2],
  }


def plot(path: Path = OUTPUT, rows: tuple[str, ...] = ROWS) -> Path:
  from matplotlib.lines import Line2D

  plt = style.setup()
  tasks = [t for t in style.TASKS if t in FEATURE_TASKS]
  variants = {
    t: style.variants_for({r["variant"] for r in summary(t, "distance")}) for t in tasks
  }
  figure = plt.figure(
    figsize=(style.FULL_WIDTH, HEIGHT_CM[len(rows)] * style.CM), layout="constrained"
  )
  grid = figure.add_gridspec(
    len(rows),
    len(tasks),
    width_ratios=[max(len(v), 1) for v in variants.values()],
    wspace=0.04,
  )
  axes = [[None] * len(tasks) for _ in rows]
  for r in range(len(rows)):
    for c in range(len(tasks)):
      share = axes[r][0] if c else None
      axes[r][c] = figure.add_subplot(grid[r, c], sharey=share)
  draw = {"probe": probe, "distance": distance, "jaccard": jaccard}
  table = []
  for c, task in enumerate(tasks):
    names = variants[task]
    for r, kind in enumerate(rows):
      axis = axes[r][c]
      table += draw[kind](axis, task, names)
      style.clean_axes(axis)
      axis.set_xlim(-0.6, max(len(names), 1) - 0.4)
      axis.set_xticks(range(len(names)))
      axis.tick_params(axis="x", length=0)
      if r == len(rows) - 1:
        axis.set_xticklabels(
          [style.VARIANTS[v].name for v in names],
          rotation=45,
          ha="right",
          rotation_mode="anchor",
        )
      else:
        axis.set_xticklabels([])
      if c:
        axis.tick_params(axis="y", labelleft=False, length=0)
        axis.spines["left"].set_visible(False)
      if c == 0:
        axis.set_ylabel(TITLES[kind])
    axes[0][c].set_title(style.TASKS[task].name, fontsize=style.LABEL_SIZE, pad=4)
  # One probe scale for all tasks: up to the highest upper CI, in steps of 5 cm.
  highest = max(
    (
      r[k]
      for r in table
      if r["measure"] == "probe_position_error_cm"
      for k in ("twin_ci_high", "real_ci_high", "real")
      if k in r
    ),
    default=PROBE_STEP,
  )
  limits = {
    "probe": PROBE_STEP * math.ceil(highest / PROBE_STEP),
    "distance": DISTANCE_LIMIT,
    "jaccard": 1,
  }
  for r, kind in enumerate(rows):
    if kind in limits:
      axes[r][0].set_ylim(0, limits[kind])
  figure.legend(
    handles=[
      Line2D([], [], marker="o", ms=5, mfc="white", mec="#52514e", lw=0, label="Twin"),
      Line2D([], [], marker="o", ms=5, color="#52514e", lw=0, label="Real"),
    ],
    loc="outside upper center",
    ncol=2,
  )
  for row in table:
    row["interval"] = "bootstrap 95% percentile CI over trials, 1000 resamples"
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Probe error, feature distance and Jaccard of every variant."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  path = parser.parse_args(argv).output
  print(plot(path))
  # Without the Jaccard row, for a version that leaves HiResCAM to its own figure.
  print(plot(path.with_name(f"{path.name}_probe_distance"), ROWS[:2]))


if __name__ == "__main__":
  main()
