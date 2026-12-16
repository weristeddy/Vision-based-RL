from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, read_csv, write_csv

OUTPUT = OUT / "fig_learning_curves"
# Lift-Cube logs no held_at_goal during training; at_goal (the cube within 5 cm
# of the goal at the last step) equals it at wood049 in 17 of 18 final runs.
METRIC = {"lift_cube": "at_goal", "push_t": "overlap", "push_chain": "chain_overlap"}
Y_LABEL = {
  "lift_cube": "Success rate (%)",
  "push_t": "Final overlap (%)",
  "push_chain": "Final overlap (%)",
}
HEIGHT_CM = 5.0
Y_LIMITS = (0, 102)
Y_TICKS = range(0, 101, 20)
X_ROUND = 1000
LEGEND_COLUMNS = 4


def curves(task: str, only: tuple[str, ...] = ()) -> tuple[list[dict], float | None]:
  path = OUT / f"learning_curves_{task}.csv"
  if not path.is_file():
    return [], None
  rows = [r for r in read_csv(path) if r["metric"] == METRIC[task]]
  teacher = [r for r in rows if r["variant"] == "Teacher"]
  final = (
    100 * float(max(teacher, key=lambda r: int(r["iteration"]))["value"])
    if teacher
    else None
  )
  out = []
  present = {r["variant"] for r in rows}
  chosen = [v for v in only if v in present] if only else style.variants_for(present)
  for variant in chosen:
    runs: dict[str, dict[int, float]] = {}
    for r in rows:
      if r["variant"] == variant:
        runs.setdefault(r["run"], {})[int(r["iteration"])] = 100 * float(r["value"])
    shared = sorted(set.intersection(*(set(h) for h in runs.values())))
    values = np.array([[h[i] for i in shared] for h in runs.values()])
    std = values.std(0, ddof=1) if len(values) > 1 else np.zeros(len(shared))
    for i, iteration in enumerate(shared):
      out.append(
        {
          "task": task,
          "variant": variant,
          "iteration": iteration,
          "metric": METRIC[task],
          "seeds": len(values),
          "mean": values[:, i].mean(),
          "std": std[i],
          "band": "mean ± 1 std over seeds",
        }
      )
  if final is not None:
    out.append(
      {
        "task": task,
        "variant": "Teacher",
        "iteration": "final",
        "metric": METRIC[task],
        "seeds": 1,
        "mean": final,
        "std": "",
        "band": "",
      }
    )
  return out, final


def plot(output: Path = OUTPUT) -> Path:
  from matplotlib.lines import Line2D

  plt = style.setup()
  figure, axes = plt.subplots(
    1,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table, shown = [], []
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    rows, teacher = curves(task)
    table += rows
    for variant in dict.fromkeys(
      r["variant"] for r in rows if r["variant"] != "Teacher"
    ):
      spec = style.VARIANTS[variant]
      part = [r for r in rows if r["variant"] == variant]
      x = np.array([r["iteration"] for r in part])
      mean = np.array([r["mean"] for r in part])
      std = np.array([r["std"] for r in part])
      axis.fill_between(
        x, mean - std, mean + std, color=spec.color, alpha=style.BAND_ALPHA, lw=0
      )
      axis.plot(x, mean, color=spec.color, lw=style.CURVE_WIDTH, solid_capstyle="round")
      shown.append(variant)
    if teacher is not None:
      axis.axhline(teacher, zorder=1, **style.TEACHER_LINE)
    style.panel_label(axis, letter, style.TASKS[task].name)
    style.clean_axes(axis)
    axis.set_ylim(*Y_LIMITS)
    axis.set_yticks(Y_TICKS)
    axis.set_ylabel(Y_LABEL[task])
    axis.yaxis.set_tick_params(labelleft=True)
    axis.set_xlabel("Distillation iteration")
    axis.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if v else "0")
    if rows:
      last = max(r["iteration"] for r in rows if r["variant"] != "Teacher")
      axis.set_xlim(0, X_ROUND * np.ceil(last / X_ROUND))
    else:
      axis.set_xticks([])
  handles = [
    Line2D([], [], color=style.VARIANTS[v].color, lw=2.0, label=style.VARIANTS[v].name)
    for v in style.variants_for(shown)
  ]
  handles.append(Line2D([], [], label="Teacher", **style.TEACHER_LINE))
  figure.legend(
    handles=handles,
    loc="outside upper center",
    ncol=LEGEND_COLUMNS,
    handlelength=1.6,
    columnspacing=1.6,
  )
  write_csv(output.with_suffix(".csv"), table)
  return style.save(figure, output)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Students' learning curves per task.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
