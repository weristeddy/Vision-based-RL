from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT, write_csv
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.plots.common import output
from vbrl.analysis.replay import TASKS

OUTPUT = output("behavior", "table_replay")
# Control steps at 20 Hz.
WINDOWS = (("0-5 s", 0, 100), ("5-10 s", 100, 200), ("10 s and later", 200, 10**6))


def summary() -> list[dict]:
  out = []
  for task in TASKS:
    path = OUT / f"replay_{task}.csv.gz"
    rows = _read(path) if path.is_file() else []
    for geometry in ("flat", "tilted"):
      for name, low, high in WINDOWS:
        part = [
          r for r in rows if r["geometry"] == geometry and low <= int(r["step"]) < high
        ]
        if not part:
          continue
        error = np.array([float(r["position_error_mm"]) for r in part])
        out.append(
          {
            "task": task,
            "geometry": geometry,
            "window": name,
            "frames": len(part),
            "trials": len({r["trial"] for r in part}),
            "position_error_mm_median": float(np.median(error)),
            "position_error_mm_p90": float(np.percentile(error, 90)),
          }
        )
  return out


def build() -> Any:
  table = summary()
  if not table:
    return None
  lines = [
    r"\begin{tabular}{lllccc}",
    r"\toprule",
    r"Task & Table & Time & Frames & Median (mm) & p90 (mm) \\",
    r"\midrule",
  ]
  for r in table:
    lines.append(
      f"{style.TASKS[r['task']].name} & {r['geometry']} & {r['window']} & "
      f"{r['frames']} & {r['position_error_mm_median']:.0f} & "
      f"{r['position_error_mm_p90']:.0f}" + r" \\"
    )
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Replayed real commands: simulated against real object position."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
