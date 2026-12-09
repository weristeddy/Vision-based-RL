from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import MAIN_MEASURE, pick, summary
from vbrl.analysis.probes import main_target

OUTPUT = output("features", "fig_feature_overview")
HEIGHT_CM = 10.5
PROBE = "linear"
PROBE_LIMIT = 235
DISTANCE_LIMIT = 2.4
OFFSET = 0.16
GUIDE = {"color": "#8a8984", "lw": 0.7, "ls": (0, (4, 2.5)), "zorder": 2.5}


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.lines import Line2D

  plt = style.setup()
  figure, axes = plt.subplots(
    2,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey="row",
    layout="constrained",
  )
  table = []
  for column, (letter, task) in enumerate(zip("abc", style.TASKS, strict=True)):
    probes, distance = summary(task, "probes"), summary(task, "distance")
    rows = (
      [
        r
        for r in probes
        if r.get("target") == main_target(task) and r["probe"] == PROBE
      ]
      if probes
      else []
    )
    variants = style.variants_for({r["variant"] for r in distance})
    top, bottom = axes[0, column], axes[1, column]
    baseline = pick(rows, set="mean_baseline", measure=MAIN_MEASURE)
    for x, variant in enumerate(variants):
      spec = style.VARIANTS[variant]
      values = {
        name: pick(rows, variant=variant, set=name, measure=MAIN_MEASURE)
        for name in ("sim_test", "sim_twin", "real")
      }
      if baseline is not None and all(values.values()):
        scale = 100 / float(baseline["mean"])
        held = float(values["sim_test"]["mean"]) * scale
        row: dict[str, Any] = {
          "task": task,
          "variant": variant,
          "measure": "probe_error_percent_of_mean_baseline",
          "held_out": held,
        }
        points = []
        for name, key, dx, face in (
          ("sim_twin", "twin", -OFFSET, "white"),
          ("real", "real", OFFSET, spec.color),
        ):
          mean, low, high = (
            float(values[name][k]) * scale for k in ("mean", "ci_low", "ci_high")
          )
          top.errorbar(
            x + dx,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="o",
            ms=5.5,
            mfc=face,
            mec=spec.color,
            mew=1.2,
            ecolor=spec.color,
            elinewidth=0.7,
            capsize=1.5,
            capthick=0.7,
            zorder=3,
          )
          points.append((x + dx, mean))
          row |= {key: mean, f"{key}_ci_low": low, f"{key}_ci_high": high}
        top.plot(*zip(*points, strict=True), color=spec.color, lw=1.2, zorder=2)
        row["mean_baseline_mm"] = float(baseline["mean"])
        table.append(row)
      r = pick(distance, variant=variant, measure="r_real")
      if r is not None:
        mean, low, high = (float(r[k]) for k in ("mean", "ci_low", "ci_high"))
        bottom.bar(
          x,
          mean,
          0.7,
          color=spec.color,
          lw=0,
          yerr=[[mean - low], [high - mean]],
          error_kw={"elinewidth": 0.7, "capsize": 1.5, "capthick": 0.7},
        )
        table.append(
          {
            "task": task,
            "variant": variant,
            "measure": "r_real",
            "real": mean,
            "real_ci_low": low,
            "real_ci_high": high,
          }
        )
    top.axhline(100, **GUIDE)
    bottom.axhline(1, **GUIDE)
    style.panel_label(top, letter, style.TASKS[task].name)
    for axis in (top, bottom):
      style.clean_axes(axis)
      axis.set_xlim(-0.6, max(len(variants), 1) - 0.4)
      axis.set_xticks(range(len(variants)))
      axis.tick_params(axis="x", length=0)
      axis.yaxis.set_tick_params(labelleft=True)
    top.set_xticklabels([])
    bottom.set_xticklabels([style.VARIANTS[v].name for v in variants])
  axes[0, 0].set_ylim(0, PROBE_LIMIT)
  axes[1, 0].set_ylim(0, DISTANCE_LIMIT)
  axes[0, 0].set_ylabel("Probe error\n(% of mean baseline)")
  axes[1, 0].set_ylabel(r"Feature shift $r_\mathrm{real}$")
  for axis in axes[1]:
    axis.tick_params(axis="x", labelrotation=45)
    for label in axis.get_xticklabels():
      label.set(ha="right", rotation_mode="anchor")
  figure.legend(
    handles=[
      Line2D(
        [], [], marker="o", ms=5, mfc="white", mec="#52514e", lw=0, label="Sim twin"
      ),
      Line2D([], [], marker="o", ms=5, color="#52514e", lw=0, label="Real"),
    ],
    loc="outside upper center",
    ncol=2,
  )
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Linear probe and feature shift of every variant across tasks."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
