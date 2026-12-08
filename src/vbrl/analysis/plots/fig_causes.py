from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import pick, real_outcome, summary
from vbrl.analysis.probes import main_target

OUTPUT = output("features/distance", "fig_causes")
HEIGHT_CM = 6.0
X_LABEL = r"$r_\mathrm{real} = D_\mathrm{real} / D_\mathrm{state}$"
Y_LABEL = "Probe error real / twin"
LABEL_OFFSET_PT = (4, 3)
LOG_TICKS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50)
GUIDE = {"color": "#b8b7b2", "lw": 0.7, "ls": (0, (3, 2)), "zorder": 0}


def points(task: str) -> list[dict]:
  probes, distance = summary(task, "probes"), summary(task, "distance")
  outcome = real_outcome(task)
  out = []
  for variant in style.variants_for({r["variant"] for r in distance}):
    r = pick(distance, variant=variant, measure="r_real")
    q = pick(
      probes,
      variant=variant,
      target=main_target(task),
      probe="linear",
      measure="position_error_ratio",
    )
    if r is None or q is None:
      continue
    result = outcome.get(variant, {})
    out.append(
      {
        "task": task,
        "variant": variant,
        "r_real": float(r["mean"]),
        "r_real_ci_low": float(r["ci_low"]),
        "r_real_ci_high": float(r["ci_high"]),
        "probe_ratio": float(q["mean"]),
        "probe_ratio_ci_low": float(q["ci_low"]),
        "probe_ratio_ci_high": float(q["ci_high"]),
        "probe_ratio_sets": q["set"],
        "real_outcome": result.get("label", ""),
        "interval": r["interval"],
      }
    )
  return out


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.lines import Line2D
  from matplotlib.ticker import FixedLocator, NullFormatter

  plt = style.setup()
  figure, axes = plt.subplots(
    1,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table, shown = [], set()
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    for p in points(task):
      spec = style.VARIANTS[p["variant"]]
      x, y = p["r_real"], p["probe_ratio"]
      axis.errorbar(
        x,
        y,
        xerr=[[x - p["r_real_ci_low"]], [p["r_real_ci_high"] - x]],
        yerr=[[y - p["probe_ratio_ci_low"]], [p["probe_ratio_ci_high"] - y]],
        color=spec.color,
        lw=0.8,
        capsize=0,
        marker=spec.marker,
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=0.5,
      )
      axis.annotate(
        p["real_outcome"],
        (x, y),
        xytext=LABEL_OFFSET_PT,
        textcoords="offset points",
        fontsize=style.TICK_SIZE,
        color=style.INK,
      )
      shown.add(p["variant"])
      table.append(p)
    axis.set_xscale("log")
    axis.set_yscale("log")
    for scaled in (axis.xaxis, axis.yaxis):
      scaled.set_major_locator(FixedLocator(LOG_TICKS))
      scaled.set_major_formatter(lambda v, _: f"{v:g}")
      scaled.set_minor_formatter(NullFormatter())
    axis.axvline(1.0, **GUIDE)
    axis.axhline(1.0, **GUIDE)
    style.panel_label(axis, letter, style.TASKS[task].name)
    style.clean_axes(axis)
    axis.grid(False)
    axis.set_xlabel(X_LABEL)
    axis.yaxis.set_tick_params(labelleft=True)
  axes[0].set_ylabel(Y_LABEL)
  handles = [
    Line2D(
      [],
      [],
      color=style.VARIANTS[v].color,
      marker=style.VARIANTS[v].marker,
      lw=0,
      markersize=5,
      label=style.VARIANTS[v].name,
    )
    for v in style.variants_for(shown)
  ]
  figure.legend(handles=handles, loc="outside upper center", ncol=4)
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Feature shift against probe transfer.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
