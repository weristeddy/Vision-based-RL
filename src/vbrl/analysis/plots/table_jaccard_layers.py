from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.jaccard_layers import LAYERS
from vbrl.analysis.jaccard_layers import path as layers_path
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick

OUTPUT = output("features/hirescam", "table_jaccard_layers")
IMAGES = ("sim_twin", "real")


def cell(rows: list[dict], variant: str, layer: str) -> str:
  values = [pick(rows, variant=variant, layer=layer, image=i) for i in IMAGES]
  if not all(values):
    return "--"
  if float(values[0]["zero_maps"]) == 1.0:
    return "zero maps"
  return r" $\to$ ".join(f"{float(v['mean']):.2f}" for v in values)


def build(path: Path = OUTPUT) -> Path:
  data = {
    t: read_csv(layers_path(t)) for t in FEATURE_TASKS if layers_path(t).is_file()
  }
  names = " & ".join(style.TASKS[t].name for t in data)
  lines = [
    r"% HiResCAM Jaccard, twin $\to$ real; the analysis uses the first layer of each",
    r"% variant listed (its last conv layer, the ViT's patch embedding)",
    r"\begin{tabular}{ll" + "c" * len(data) + "}",
    r"\toprule",
    rf"Variant & Layer & {names} \\",
    r"\midrule",
  ]
  for variant, layers in LAYERS.items():
    for k, layer in enumerate(layers):
      name = style.VARIANTS[variant].name if k == 0 else ""
      cells = " & ".join(cell(rows, variant, layer) for rows in data.values())
      lines.append(f"{name} & {layer} & {cells} \\\\")
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(path.with_suffix(".csv"), [r for rows in data.values() for r in rows])
  path.with_suffix(".tex").write_text("\n".join(lines))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="HiResCAM Jaccard of the Scratch CNN and ViT at several layers."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
