from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.appearance import CHANGES
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.mechanism_bars import rows

OUTPUT = output("features/mechanism", "fig_appearance")
# Every variant, DINOv3 + AFA included.
APPENDIX = output("features/mechanism", "fig_appearance_appendix")
HEIGHT_CM = 17.0
SHORT = {
  "brightness": r"B $\times$",
  "gamma": r"$\gamma$ ",
  "hue": "H ",
  "saturation": r"S $\times$",
}


def groups() -> list[tuple[str, str, str, str]]:
  # (part, change, amount, tick label), arm first, then the object.
  out = []
  for part in ("arm", "object"):
    for p, kind, amounts in CHANGES:
      if p == part:
        out += [
          (
            part,
            kind,
            f"{a}",
            SHORT[kind] + (f"${a:+g}^\\circ$" if kind == "hue" else f"{a:g}"),
          )
          for a in amounts
        ]
    out.append((part, "real mean color", "", "Mean color"))
    out.append((part, "real aligned", "", "Real, aligned"))
  return out


def _values(task: str) -> dict:
  out = {}
  for r in rows("appearance", task):
    if r["measure"] == "D / D_state":
      out[(r["variant"], r["part"], r["change"], r["amount"])] = float(r["mean"])
  for r in rows("misalignment", task):
    if r["measure"] == "D / D_state" and r["delta"] == "aligned":
      part = r["perturbation"].removeprefix("real_")
      out[(r["variant"], part, "real aligned", "")] = float(r["mean"])
  return out


def plot(path: Path = OUTPUT, appendix: bool = False) -> Path:
  plt = style.setup()
  figure, axes = plt.subplots(
    len(style.TASKS),
    1,
    figsize=(style.FULL_WIDTH, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  order, table, handles = groups(), [], {}
  for axis, letter, task in zip(axes, "abc", style.TASKS, strict=True):
    values = _values(task)
    variants = style.variants_for({k[0] for k in values}, appendix)
    spread = np.linspace(-0.3, 0.3, len(variants)) if len(variants) > 1 else [0.0]
    spread = spread[: len(variants)]
    for offset, variant in zip(spread, variants, strict=True):
      spec = style.VARIANTS[variant]
      xs, ys = [], []
      for x, (part, kind, amount, _) in enumerate(order):
        value = values.get((variant, part, kind, amount))
        if value is not None:
          xs.append(x + offset)
          ys.append(value)
          table.append(
            {
              "task": task,
              "variant": variant,
              "part": part,
              "change": kind,
              "amount": amount,
              "d_over_d_state": value,
            }
          )
      handles.setdefault(
        spec.name,
        axis.scatter(xs, ys, s=9, marker=spec.marker, color=spec.color, lw=0),
      )
      real = values.get((variant, "", "real image", ""))
      if real is not None:
        axis.plot(
          len(order) - 0.2,
          real,
          marker="_",
          ms=9,
          mew=1.6,
          color=spec.color,
          clip_on=False,
        )
    split = sum(1 for g in order if g[0] == "arm") - 0.5
    axis.axvline(split, color="#8a8984", lw=0.7)
    axis.text(
      split / 2,
      1.02,
      "Arm",
      transform=axis.get_xaxis_transform(),
      ha="center",
      va="bottom",
    )
    axis.text(
      (split + len(order)) / 2,
      1.02,
      "Object",
      transform=axis.get_xaxis_transform(),
      ha="center",
      va="bottom",
    )
    axis.set_yscale("log")
    style.clean_axes(axis)
    style.panel_label(axis, letter, style.TASKS[task].name)
    axis.set_xlim(-0.7, len(order) + 0.2)
    axis.set_xticks(range(len(order)), [g[3] for g in order])
    axis.tick_params(axis="x", length=0, labelrotation=90, labelsize=7)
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
    description="Feature shift of the twins against appearance changes."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(plot(parser.parse_args(argv).output))
  print(plot(APPENDIX, appendix=True))


if __name__ == "__main__":
  main()
