from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.mechanism import OUT, SIGMAS
from vbrl.analysis.plots.common import output

OUTPUT = output("features/mechanism", "fig_blur")
# Every variant, DINOv3 + AFA included.
APPENDIX = output("features/mechanism", "fig_blur_appendix")
HEIGHT_CM = 9.5
TICKS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
MEASURES = (("D_real", r"$D_\mathrm{real}$"), ("r_real", r"$r_\mathrm{real}$"))


def rows(task: str) -> list[dict]:
  path = OUT / f"blur_{task}.csv"
  return (
    [r for r in read_csv(path) if r["condition"] == "both"] if path.is_file() else []
  )


def plot(path: Path = OUTPUT, appendix: bool = False) -> Path:
  from matplotlib.ticker import NullLocator

  plt = style.setup()
  figure, axes = plt.subplots(
    len(MEASURES),
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharex=True,
    sharey="row",
    layout="constrained",
  )
  table, handles = [], {}
  for column, (letter, task) in enumerate(zip("abc", style.TASKS, strict=True)):
    data = rows(task)
    for variant in style.variants_for({r["variant"] for r in data}, appendix):
      spec = style.VARIANTS[variant]
      for row, (measure, _) in enumerate(MEASURES):
        points = sorted(
          (float(r["sigma"]), float(r["mean"]))
          for r in data
          if r["variant"] == variant and r["measure"] == measure
        )
        if not points:
          continue
        x = [SIGMAS.index(s) for s, _ in points]
        (line,) = axes[row, column].plot(
          x,
          [v for _, v in points],
          color=spec.color,
          marker=spec.marker,
          ms=style.MARKER_SIZE,
          lw=style.CURVE_WIDTH,
        )
        handles.setdefault(spec.name, line)
        table += [
          {"task": task, "variant": variant, "measure": measure, "sigma": s, "mean": v}
          for s, v in points
        ]
    style.panel_label(axes[0, column], letter, style.TASKS[task].name)
  for axis in axes.flat:
    style.clean_axes(axis)
    axis.set_xticks(range(len(SIGMAS)), [f"{s:g}" for s in SIGMAS])
    axis.yaxis.set_tick_params(labelleft=True)
  axes[0, 0].set_yscale("log")
  axes[0, 0].set_yticks(TICKS, [f"{t:g}" for t in TICKS], minor=False)
  axes[0, 0].yaxis.set_minor_locator(NullLocator())
  for row, (_, label) in enumerate(MEASURES):
    axes[row, 0].set_ylabel(label)
  for axis in axes[1]:
    axis.axhline(1, color="#8a8984", lw=0.7, ls=(0, (4, 2.5)), zorder=1)
    axis.set_xlabel(r"Blur $\sigma$ (px)")
  figure.legend(
    handles=list(handles.values()),
    labels=list(handles),
    loc="outside upper center",
    ncol=4,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Feature shift against image blur.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))
  print(plot(APPENDIX, appendix=True))


if __name__ == "__main__":
  main()
