from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.alignment import OFFSETS_MM, SHIFTS_PX
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.mechanism_bars import rows

OUTPUT = output("features/mechanism", "fig_misalignment")
# Every variant, DINOv3 + AFA included.
APPENDIX = output("features/mechanism", "fig_misalignment_appendix")
HEIGHT_CM = 15.0
# (perturbation, x label, measured offset as (part, unit) for the shaded band).
ROWS = (
  ("object", "Object offset (mm)", ("object", "mm")),
  ("arm", "Gripper offset (mm)", ("arm", "mm")),
  ("image", "Image shift (px)", ("arm", "px")),
)
BAND = "#d9d8d3"


def _band(task: str, part: str, unit: str) -> tuple[float, float, float] | None:
  for r in rows("offsets", task):
    if (r["part"], r["measure"], r["unit"]) == (part, "best-shift offset", unit):
      return float(r["p10"]), float(r["median"]), float(r["p90"])
  return None


def plot(path: Path = OUTPUT, appendix: bool = False) -> Path:
  plt = style.setup()
  figure, axes = plt.subplots(
    len(ROWS),
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table, handles = [], {}
  for column, (letter, task) in enumerate(zip("abc", style.TASKS, strict=True)):
    data = [r for r in rows("misalignment", task) if r["measure"] == "D / D_state"]
    variants = style.variants_for({r["variant"] for r in data}, appendix)
    for row, (kind, label, (part, unit)) in enumerate(ROWS):
      axis = axes[row, column]
      deltas = SHIFTS_PX if kind == "image" else OFFSETS_MM[kind]
      band = _band(task, part, unit)
      if band is not None:
        axis.axvspan(max(band[0], 0.3), band[2], color=BAND, lw=0, zorder=0)
        axis.axvline(max(band[1], 0.3), color="#8a8984", lw=0.7, zorder=0.5)
      right = max(deltas) * 1.6
      for variant in variants:
        spec = style.VARIANTS[variant]
        found = {
          float(r["delta"]): float(r["mean"])
          for r in data
          if r["variant"] == variant and r["perturbation"] == kind
        }
        if not found:
          continue
        x = [d for d in deltas if d in found]
        (line,) = axis.plot(
          x,
          [found[d] for d in x],
          color=spec.color,
          marker=spec.marker,
          ms=style.MARKER_SIZE,
          lw=style.CURVE_WIDTH,
        )
        handles.setdefault(spec.name, line)
        real = next(
          float(r["mean"])
          for r in data
          if r["variant"] == variant and r["perturbation"] == "real"
        )
        axis.plot(
          right, real, marker="_", ms=9, mew=1.6, color=spec.color, clip_on=False
        )
        table += [
          {
            "task": task,
            "variant": variant,
            "perturbation": kind,
            "delta": d,
            "d_over_d_state": found[d],
            "real_r_real": real,
          }
          for d in x
        ]
      axis.set_xscale("log")
      axis.set_xticks(deltas, [f"{d:g}" for d in deltas])
      axis.minorticks_off()
      axis.set_xlim(min(deltas) / 1.4, right * 1.15)
      axis.set_yscale("log")
      style.clean_axes(axis)
      axis.yaxis.set_tick_params(labelleft=True)
      axis.set_xlabel(label)
    style.panel_label(axes[0, column], letter, style.TASKS[task].name)
  for axis in axes[:, 0]:
    axis.set_ylabel(r"$D / D_\mathrm{state}$")
  figure.legend(
    handles=list(handles.values()),
    labels=list(handles),
    loc="outside upper center",
    ncol=4,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Feature shift of the twins against rendered misalignment."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))
  print(plot(APPENDIX, appendix=True))


if __name__ == "__main__":
  main()
