from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import pick, summary

OUTPUT = output("features/hirescam", "fig_jaccard")
HEIGHT_CM = 6.6
IMAGES = (("sim_twin", "twin", "white"), ("real", "real", None))


def _variants(task: str) -> list[str]:
  return style.variants_for({r["variant"] for r in summary(task, "jaccard")})


def plot(path: Path = OUTPUT) -> Path:
  from matplotlib.lines import Line2D

  plt = style.setup()
  variants = {t: _variants(t) for t in style.TASKS}
  figure, axes = plt.subplots(
    1,
    len(style.TASKS),
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
    squeeze=False,
    gridspec_kw={
      "width_ratios": [max(len(v), 1) for v in variants.values()],
      "wspace": 0.04,
    },
  )
  table = []
  for column, (letter, task) in enumerate(zip("abc", style.TASKS, strict=True)):
    axis, names, rows = axes[0, column], variants[task], summary(task, "jaccard")
    for x, variant in enumerate(names):
      color = style.VARIANTS[variant].color
      values = {
        key: pick(rows, variant=variant, image=image) for image, key, _ in IMAGES
      }
      if not all(values.values()):
        continue
      row: dict[str, Any] = {"task": task, "variant": variant}
      points = []
      for _, key, face in IMAGES:
        mean, low, high = (float(values[key][k]) for k in ("mean", "ci_low", "ci_high"))
        axis.errorbar(
          x,
          mean,
          yerr=[[mean - low], [high - mean]],
          fmt="o",
          ms=4.5,
          mfc=face or color,
          mec=color,
          mew=1.2,
          ecolor=color,
          elinewidth=0.8,
          capsize=2,
          capthick=0.7,
          zorder=4 if face else 3,
        )
        points.append((x, mean))
        row |= {key: mean, f"{key}_ci_low": low, f"{key}_ci_high": high}
      axis.plot(*zip(*points, strict=True), color=color, lw=1.0, zorder=2)
      table.append(row)
    style.clean_axes(axis)
    style.panel_label(axis, letter, style.TASKS[task].name)
    axis.set_xlim(-0.6, max(len(names), 1) - 0.4)
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(
      [style.VARIANTS[v].name for v in names],
      rotation=45,
      ha="right",
      rotation_mode="anchor",
    )
    axis.tick_params(axis="x", length=0)
    if column:
      axis.tick_params(axis="y", length=0)
      axis.spines["left"].set_visible(False)
  axes[0, 0].set_ylim(0, 1)
  axes[0, 0].set_ylabel("Jaccard index")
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
    description="HiResCAM Jaccard index on twins and real frames, every variant."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()


__all__ = ["plot"]
