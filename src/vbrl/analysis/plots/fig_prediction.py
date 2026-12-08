from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.plots.common import HELD_OUT, output, scene_label
from vbrl.analysis.stats import spearman

INPUT = output("prediction", "predictors").with_suffix(".csv")
OUTPUT = output("prediction", "fig_prediction")
HEIGHT_CM = 6.5
GROUP_COLORS = {"Simulation success": "#8a8984", "Feature measures": "#3d3d3a"}
OUTCOME = {
  "lift_cube": "real_successes",
  "push_t": "real_mean_final_overlap",
  "push_chain": "real_mean_final_overlap",
}
SIMULATION = ("sim_training", *(f"sim_{s}" for s in HELD_OUT["push_t"]))
FEATURES = ("probe_error_real_mm", "r_real", "jaccard_real")
NAMES = {
  "sim_training": "Training",
  **{f"sim_{s}": scene_label("push_t", s) for s in HELD_OUT["push_t"]},
  "probe_error_real_mm": "Probe error (real)",
  "r_real": r"$r_\mathrm{real}$",
  "jaccard_real": "Jaccard (real)",
}


def _rank(values: list) -> Any:
  from scipy.stats import rankdata

  data = np.array([np.nan if v == "" else float(v) for v in values])
  out = np.full(len(data), np.nan)
  keep = ~np.isnan(data)
  if keep.any():
    out[keep] = rankdata(data[keep]) / keep.sum()
  return out


def pooled(table: list[dict], column: str) -> tuple[Any, Any, list[str]]:
  xs, ys, tasks = [], [], []
  for task in style.TASKS:
    part = [r for r in table if r["task"] == task and r["appendix_only"] == "False"]
    if not part:
      continue
    xs += list(_rank([r.get(column, "") for r in part]))
    ys += list(_rank([r[OUTCOME[task]] for r in part]))
    tasks += [task] * len(part)
  return np.array(xs), np.array(ys), tasks


def plot(path: Path = OUTPUT) -> Path:
  plt = style.setup()
  table = read_csv(INPUT)
  results = []
  for group, columns in (
    ("Simulation success", SIMULATION),
    ("Feature measures", FEATURES),
  ):
    for column in columns:
      x, y, _ = pooled(table, column)
      rho, low, high, kept = spearman(x, y)
      results.append(
        {
          "group": group,
          "predictor": column,
          "rho": rho,
          "ci_low": low,
          "ci_high": high,
          "points": int((~np.isnan(x) & ~np.isnan(y)).sum()),
          "bootstrap_resamples_kept": kept,
          "ranks": "within task, pooled over tasks",
        }
      )
  figure, (bars, scatter) = plt.subplots(
    1,
    2,
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    layout="constrained",
    gridspec_kw={"width_ratios": (1.2, 1)},
  )
  labels, y = [], 0
  for group in ("Simulation success", "Feature measures"):
    for r in (r for r in results if r["group"] == group):
      color = GROUP_COLORS[group]
      if not np.isnan(r["rho"]):
        bars.barh(y, r["rho"], color=color, height=0.7, lw=0)
        bars.errorbar(
          r["rho"],
          y,
          xerr=[[r["rho"] - r["ci_low"]], [r["ci_high"] - r["rho"]]],
          color=style.INK,
          lw=0.8,
          capsize=2,
        )
      labels.append((y, NAMES[r["predictor"]]))
      y += 1
    y += 0.6
  bars.set_yticks([p for p, _ in labels], [n for _, n in labels])
  bars.invert_yaxis()
  bars.axvline(0, color=style.AXIS_COLOR, lw=0.6)
  bars.set_xlim(-1, 1)
  bars.set_xlabel(r"Spearman $\rho$ with the real outcome")
  bars.tick_params(axis="y", length=0)
  style.panel_label(bars, "a")
  valid = [r for r in results if not np.isnan(r["rho"])]
  if valid:
    best = max(valid, key=lambda r: abs(r["rho"]))
    x, outcome, tasks = pooled(table, best["predictor"])
    for task in style.TASKS:
      chosen = [i for i, t in enumerate(tasks) if t == task]
      scatter.scatter(
        x[chosen],
        outcome[chosen],
        marker=style.TASKS[task].marker,
        color=style.AXIS_COLOR,
        s=22,
        label=style.TASKS[task].name,
        edgecolors="white",
        linewidths=0.5,
      )
    scatter.set_xlabel(f"{NAMES[best['predictor']]} (rank within task)")
    scatter.set_ylabel("Real outcome (rank within task)")
    scatter.legend(loc="lower right")
  style.clean_axes(scatter)
  style.panel_label(scatter, "b")
  write_csv(path.with_suffix(".csv"), results)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Predictors of the real outcome.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
