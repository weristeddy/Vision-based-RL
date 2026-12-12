from __future__ import annotations

from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.mechanism import OUT

GUIDE = {"color": "#8a8984", "lw": 0.7, "ls": (0, (4, 2.5)), "zorder": 1}
GREY = "#52514e"


def rows(kind: str, task: str) -> list[dict]:
  path = OUT / f"{kind}_{task}.csv"
  return read_csv(path) if path.is_file() else []


def bars(
  path: Path,
  parts: tuple[tuple[str, str, float, str], ...],
  values: Any,
  reference: Any,
  ylabel: str,
  reference_label: str,
  height_cm: float,
  guide: float | None = None,
  appendix: bool = False,
) -> Path:
  # One row per task; per variant one bar per (part, label, alpha, hatch) (variant color, alpha and hatch
  # per part, 95 % CI) and a reference line across the group. values(task, variant)
  # -> {part: (mean, low, high)}; reference(task, variant) -> float or None.
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  plt = style.setup()
  plt.rcParams["hatch.linewidth"] = 0.6
  figure, axes = plt.subplots(
    len(style.TASKS),
    1,
    figsize=(style.FULL_WIDTH, height_cm * style.CM),
    sharey=True,
    layout="constrained",
  )
  width = 0.8 / len(parts)
  table = []
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    found = {}
    for variant in style.VARIANTS:
      got = values(task, variant)
      if got:
        found[variant] = got
    variants = style.variants_for(set(found), appendix)
    for x, variant in enumerate(variants):
      spec = style.VARIANTS[variant]
      for k, (part, _, alpha, hatch) in enumerate(parts):
        if part not in found[variant]:
          continue
        mean, low, high = found[variant][part]
        offset = (k - (len(parts) - 1) / 2) * width
        axis.bar(
          x + offset,
          mean,
          width,
          color=spec.color,
          alpha=alpha,
          hatch=hatch,
          edgecolor="white" if hatch else "none",
          lw=0,
        )
        if low == low:
          axis.plot([x + offset] * 2, [low, high], color=style.AXIS_COLOR, lw=0.6)
        table.append(
          {
            "task": task,
            "variant": variant,
            "part": part,
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
          }
        )
      line = reference(task, variant)
      if line is not None:
        axis.plot([x - 0.45, x + 0.45], [line] * 2, color=style.INK, lw=1.0)
        table.append(
          {"task": task, "variant": variant, "part": reference_label, "mean": line}
        )
    if guide is not None:
      axis.axhline(guide, **GUIDE)
    style.clean_axes(axis)
    style.panel_label(axis, letter, style.TASKS[task].name)
    axis.set_xlim(-0.6, max(len(variants), 1) - 0.4)
    axis.set_xticks(range(len(variants)), [style.VARIANTS[v].name for v in variants])
    axis.tick_params(axis="x", length=0)
    axis.set_ylabel(ylabel)
  figure.legend(
    handles=[
      *(
        Patch(facecolor=GREY, alpha=a, hatch=h, edgecolor="white", label=label)
        for _, label, a, h in parts
      ),
      Line2D([], [], color=style.INK, lw=1.0, label=reference_label),
    ],
    loc="outside upper center",
    ncol=len(parts) + 1,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


__all__ = ["bars", "rows"]
