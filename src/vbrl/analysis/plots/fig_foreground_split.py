from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.mechanism_bars import bars, rows

OUTPUT = output("features/mechanism", "fig_foreground_split")
HEIGHT_CM = 15.0
# Each part of the real frame alone on the twin; the background from composite A.
PARTS = (
  ("arm", "Arm and gripper", 1.0, ""),
  ("cables", "Cables", 0.55, "////"),
  ("object_goal", "Object and goal", 0.3, ""),
  ("background", "Background", 0.15, ""),
)


def _found(task: str, variant: str, suffix: str) -> dict:
  out = {}
  for r in rows("split", task):
    if r["variant"] == variant and r["measure"] == f"D_part / {suffix}":
      if r["part"] in dict((p, 0) for p, *_ in PARTS):
        out[r["part"]] = tuple(float(r[c]) for c in ("mean", "ci_low", "ci_high"))
  for r in rows("background", task):
    if r["variant"] == variant and r["measure"] == f"D_background / {suffix}":
      out["background"] = tuple(float(r[c]) for c in ("mean", "ci_low", "ci_high"))
  return out


def _real(task: str, variant: str) -> float | None:
  for r in rows("background", task):
    if r["variant"] == variant and r["measure"] == "D_real / D_state":
      return float(r["mean"])
  return None


def _all(task: str, variant: str) -> float | None:
  for r in rows("split", task):
    if (r["variant"], r["part"], r["measure"]) == (variant, "all", "D_part / D_real"):
      return float(r["mean"])
  return None


def plot(path: Path = OUTPUT) -> list[Path]:
  absolute = bars(
    path,
    PARTS,
    lambda t, v: _found(t, v, "D_state"),
    _real,
    r"$D / D_\mathrm{state}$",
    r"Real image, $r_\mathrm{real}$",
    HEIGHT_CM,
  )
  shares = bars(
    path.with_name(path.name + "_shares"),
    PARTS,
    lambda t, v: _found(t, v, "D_real"),
    _all,
    r"Share of $D_\mathrm{real}$",
    "Arm, cables, object and goal together",
    HEIGHT_CM,
    guide=1.0,
  )
  appendix = bars(
    path.with_name(path.name + "_shares_appendix"),
    PARTS,
    lambda t, v: _found(t, v, "D_real"),
    _all,
    r"Share of $D_\mathrm{real}$",
    "Arm, cables, object and goal together",
    HEIGHT_CM,
    guide=1.0,
    appendix=True,
  )
  return [absolute, shares, appendix]


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Parts of the real frame and the feature shift each causes alone."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  for path in plot(parser.parse_args(argv).output):
    print(path)


if __name__ == "__main__":
  main()
