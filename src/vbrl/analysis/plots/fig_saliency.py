from __future__ import annotations

import argparse
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.saliency_common import (
  SALIENCY_CMAP,
  blank,
  load,
  overlay,
  scale,
)

OUTPUT = output("features/hirescam", "fig_saliency")
VARIANTS = ("NatureCnn-FlattenRelu",)
ROW_LABELS = (("real_sim", "sim_image", "Sim twin"), ("real", "real_image", "Real"))


def plot(chosen: dict[str, int], variants: tuple[str, ...]) -> Any:
  import matplotlib as mpl

  plt = style.setup()
  tasks = list(style.TASKS)
  side = (style.FULL_WIDTH - 3.2 * style.CM) / len(tasks)
  figure, axes = plt.subplots(
    2 * len(variants),
    len(tasks),
    figsize=(style.FULL_WIDTH, 2 * len(variants) * side + 0.8 * style.CM),
    squeeze=False,
    gridspec_kw={"wspace": 0.04, "hspace": 0.04},
  )
  data = {t: load(t) for t in tasks if t in chosen}
  table = []
  for v, variant in enumerate(variants):
    shown = [
      data[t][1][variant][key][chosen[t]]
      for t in data
      if variant in data[t][1]
      for key, _, _ in ROW_LABELS
    ]
    top = scale(shown) if shown else 1.0
    for c, task in enumerate(tasks):
      for r, (key, image, label) in enumerate(ROW_LABELS):
        axis = axes[2 * v + r, c]
        blank(axis)
        if c == 0:
          name = style.VARIANTS[variant].name
          axis.set_ylabel(label if len(variants) == 1 else f"{name}\n{label}")
        if v == 0 and r == 0:
          axis.set_title(style.TASKS[task].name, fontsize=style.LABEL_SIZE, pad=3)
        if task not in data or variant not in data[task][1]:
          continue
        pairs, maps = data[task]
        k = chosen[task]
        axis.imshow(overlay(pairs[image][k], maps[variant][key][k], top))
        table.append(
          {
            "task": task,
            "variant": variant,
            "pair": k,
            "image": label,
            "trial": str(pairs["trial"][k]),
            "step": int(pairs["step"][k]),
            "scale": top,
          }
        )
  bar = figure.colorbar(
    mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), SALIENCY_CMAP),
    ax=axes.ravel().tolist(),
    shrink=0.6,
    aspect=20,
    pad=0.01,
  )
  bar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
  bar.set_label("HiResCAM (normalized)")
  bar.outline.set_visible(False)
  write_csv(OUTPUT.with_suffix(".csv"), table)
  return style.save(figure, OUTPUT)


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Main HiResCAM figure: one chosen pair per task, e.g. "
    "--pairs lift_cube:12 push_t:40"
  )
  parser.add_argument("--pairs", nargs="+", required=True, help="TASK:PAIR")
  parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
  args = parser.parse_args(argv)
  chosen = {t: int(k) for t, k in (item.split(":") for item in args.pairs)}
  print(plot(chosen, tuple(args.variants)))


if __name__ == "__main__":
  main()
