from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.mechanism_bars import bars, rows

OUTPUT = output("features/mechanism", "fig_background")
HEIGHT_CM = 15.0
# Composite A: the real foreground on the rendered background, against the twin
# (foreground) and against the real frame (background).
PARTS = (
  ("D_foreground", "Real foreground on rendered background", 1.0, ""),
  ("D_background", "Real background", 0.4, ""),
)


def _found(task: str, variant: str, suffix: str) -> dict:
  return {
    part: tuple(float(r[c]) for c in ("mean", "ci_low", "ci_high"))
    for part, *_ in PARTS
    for r in rows("background", task)
    if r["variant"] == variant and r["measure"] == f"{part} / {suffix}"
  }


def _line(task: str, variant: str, measure: str) -> float | None:
  for r in rows("background", task):
    if r["variant"] == variant and r["measure"] == measure:
      return float(r["mean"])
  return None


def plot(path: Path = OUTPUT) -> list[Path]:
  absolute = bars(
    path,
    PARTS,
    lambda t, v: _found(t, v, "D_state"),
    lambda t, v: _line(t, v, "D_real / D_state"),
    r"$D / D_\mathrm{state}$",
    r"Real image, $r_\mathrm{real}$",
    HEIGHT_CM,
  )
  # Each variant's shares of its own D_real; the two need not sum to one.
  shares = bars(
    path.with_name(path.name + "_shares"),
    PARTS,
    lambda t, v: _found(t, v, "D_real"),
    lambda t, v: (
      sum(m for m, *_ in _found(t, v, "D_real").values())
      if _found(t, v, "D_real")
      else None
    ),
    r"Share of $D_\mathrm{real}$",
    "Sum",
    HEIGHT_CM,
    guide=1.0,
  )
  return [absolute, shares]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Foreground and background parts of the real feature shift."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  for path in plot(parser.parse_args(argv).output):
    print(path)


if __name__ == "__main__":
  main()
