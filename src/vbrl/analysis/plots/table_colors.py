from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.colors import CHANNELS
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.mechanism import OUT
from vbrl.analysis.plots.common import output

OUTPUT = output("features/mechanism", "table_colors")
LABELS = {"hue_deg": "Hue (deg)", "saturation": "Saturation", "value": "Value"}


def _centred(values: Any, centre: float) -> Any:
  return (np.asarray(values) - centre + 180) % 360 - 180


def summary(task: str) -> list[dict]:
  # Where the real mean lies in the training renders' distribution, per channel:
  # its percentile, and the training 5-95 % range. Hue relative to the training
  # circular mean.
  path = OUT / f"colors_{task}.csv.gz"
  rows = _read(path) if path.is_file() else []
  out = []
  for part in ("object", "goal"):
    for channel in CHANNELS:
      real = np.array(
        [float(r[channel]) for r in rows if (r["source"], r["part"]) == ("real", part)]
      )
      sim = np.array(
        [
          float(r[channel])
          for r in rows
          if (r["source"], r["part"]) == ("training", part)
        ]
      )
      if not len(real) or not len(sim):
        continue
      if channel == "hue_deg":
        angle = np.radians(sim)
        centre = float(
          np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()))
        )
        real, sim = _centred(real, centre), _centred(sim, centre)
      mean = float(real.mean())
      out.append(
        {
          "task": task,
          "part": part,
          "channel": channel,
          "hue_reference_deg": centre if channel == "hue_deg" else "",
          "real_mean": mean,
          "real_p10": float(np.percentile(real, 10)),
          "real_p90": float(np.percentile(real, 90)),
          "training_p5": float(np.percentile(sim, 5)),
          "training_p50": float(np.median(sim)),
          "training_p95": float(np.percentile(sim, 95)),
          "real_mean_percentile": float(100 * (sim < mean).mean()),
          "real_images": len(real),
          "training_images": len(sim),
        }
      )
  return out


def build() -> Any:
  table, lines = (
    [],
    [
      r"\begin{tabular}{lllccc}",
      r"\toprule",
      r"Task & Part & Channel & Real mean & Training 5--95\,\% & Percentile \\",
      r"\midrule",
    ],
  )
  for task in style.TASKS:
    for r in summary(task):
      table.append(r)
      lines.append(
        f"{style.TASKS[task].name} & {r['part']} & {LABELS[r['channel']]} & "
        f"{r['real_mean']:.2f} & {r['training_p5']:.2f}--{r['training_p95']:.2f} & "
        f"{r['real_mean_percentile']:.0f}" + r" \\"
      )
  if not table:
    return None
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(description="Real colors in the training range.").parse_args(
    argv
  )
  print(build())


if __name__ == "__main__":
  main()
