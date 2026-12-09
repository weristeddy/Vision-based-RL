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
ROWS = ("probe", "distance")
HEIGHT_CM = {2: 10.5, 1: 6.6}
PROBE = "linear"
LIMIT = {"probe": 200, "distance": 2.4}
YLABEL = {
  "probe": "Probe error\n(% of mean baseline)",
  "distance": r"Feature shift $r_\mathrm{real}$",
}
GUIDE_AT = {"probe": 100, "distance": 1}
GUIDE_LABEL = {
  ("probe", "distance"): "Mean baseline / $r_\\mathrm{real}=1$",
  ("probe",): "Mean baseline",
  ("distance",): "$r_\\mathrm{real}=1$",
}
GUIDE = {"color": "#8a8984", "lw": 0.7, "ls": (0, (4, 2.5)), "zorder": 2.5}


def _variants(task: str) -> list[str]:
  return style.variants_for({r["variant"] for r in summary(task, "distance")})


def probe(axis: Any, task: str, variants: list[str]) -> list[dict]:
  probes = summary(task, "probes")
  rows = [
    r for r in probes if r.get("target") == main_target(task) and r["probe"] == PROBE
  ]
  baseline = pick(rows, set="mean_baseline", measure=MAIN_MEASURE)
  table = []
  for x, variant in enumerate(variants):
    spec = style.VARIANTS[variant]
    values = {
      name: pick(rows, variant=variant, set=name, measure=MAIN_MEASURE)
      for name in ("sim_test", "sim_twin", "real")
    }
    if baseline is None or not all(values.values()):
      continue
    scale = 100 / float(baseline["mean"])
    row: dict[str, Any] = {
      "task": task,
      "variant": variant,
      "measure": "probe_error_percent_of_mean_baseline",
      "held_out": float(values["sim_test"]["mean"]) * scale,
    }
    points = []
    for name, key, face in (("sim_twin", "twin", "white"), ("real", "real", spec.color)):
      mean, low, high = (
        float(values[name][k]) * scale for k in ("mean", "ci_low", "ci_high")
      )
      axis.errorbar(
        x,
        mean,
        yerr=[[mean - low], [high - mean]],
        fmt="o",
        ms=4.5,
        mfc=face,
        mec=spec.color,
        mew=1.2,
        ecolor=spec.color,
        elinewidth=0.8,
        capsize=2,
        capthick=0.7,
        zorder=4 if face == "white" else 3,
      )
      points.append((x, mean))
      row |= {key: mean, f"{key}_ci_low": low, f"{key}_ci_high": high}
    axis.plot(*zip(*points, strict=True), color=spec.color, lw=1.0, zorder=2)
    row["mean_baseline_mm"] = float(baseline["mean"])
    table.append(row)
  return table


def distance(axis: Any, task: str, variants: list[str]) -> list[dict]:
  rows = summary(task, "distance")
  table = []
  for x, variant in enumerate(variants):
    r = pick(rows, variant=variant, measure="r_real")
    if r is None:
      continue
    mean, low, high = (float(r[k]) for k in ("mean", "ci_low", "ci_high"))
    axis.bar(
      x,
      mean,
      0.7,
      color=style.VARIANTS[variant].color,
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
  return table


def plot(path: Path = OUTPUT, kinds: tuple[str, ...] = ROWS) -> Path:
  from matplotlib.lines import Line2D

  plt = style.setup()
  variants = {t: _variants(t) for t in style.TASKS}
  figure, axes = plt.subplots(
    len(kinds),
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM[len(kinds)] * style.CM),
    sharey="row",
    layout="constrained",
    squeeze=False,
    gridspec_kw={
      "width_ratios": [max(len(v), 1) for v in variants.values()],
      "wspace": 0.04,
    },
  )
  draw = {"probe": probe, "distance": distance}
  table = []
  for column, (letter, task) in enumerate(zip("abc", style.TASKS, strict=True)):
    names = variants[task]
    for line, kind in enumerate(kinds):
      axis = axes[line, column]
      table += draw[kind](axis, task, names)
      axis.axhline(GUIDE_AT[kind], **GUIDE)
      style.clean_axes(axis)
      axis.set_xlim(-0.6, max(len(names), 1) - 0.4)
      axis.set_xticks(range(len(names)))
      axis.tick_params(axis="x", length=0)
      if column:
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
      if line < len(kinds) - 1:
        axis.set_xticklabels([])
      else:
        axis.set_xticklabels(
          [style.VARIANTS[v].name for v in names],
          rotation=45,
          ha="right",
          rotation_mode="anchor",
        )
    style.panel_label(axes[0, column], letter, style.TASKS[task].name)
  for line, kind in enumerate(kinds):
    axes[line, 0].set_ylim(0, LIMIT[kind])
    axes[line, 0].set_ylabel(YLABEL[kind])
  handles = []
  if "probe" in kinds:
    handles += [
      Line2D(
        [], [], marker="o", ms=5, mfc="white", mec="#52514e", lw=0, label="Sim twin"
      ),
      Line2D([], [], marker="o", ms=5, color="#52514e", lw=0, label="Real"),
    ]
  handles.append(Line2D([], [], label=GUIDE_LABEL[kinds], **GUIDE))
  figure.legend(handles=handles, loc="outside upper center", ncol=len(handles))
  write_csv(path.with_suffix(".csv"), table)
  return style.save(figure, path)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Linear probe and feature shift of every variant across tasks."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  path = parser.parse_args(argv).output
  print(plot(path))
  for kind in ROWS:
    print(plot(path.with_name(f"{path.name}_{kind}"), (kind,)))


if __name__ == "__main__":
  main()
