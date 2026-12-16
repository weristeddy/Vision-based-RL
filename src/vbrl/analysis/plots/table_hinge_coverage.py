from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder, in_view
from vbrl.analysis.feature_analysis import _read
from vbrl.analysis.plots.common import output
from vbrl.analysis.real_fits import path

OUTPUT = output("features/probes", "hinge_coverage")
LIMIT_DEG = 80.0


def _row(name: str, hinges: Any) -> dict:
  folded = (
    np.abs(np.degrees(np.asarray(hinges, dtype=float).reshape(-1, 2))) > LIMIT_DEG
  )
  return {
    "set": name,
    "states": len(folded),
    "any_hinge_above_80deg": float(folded.any(1).mean()),
    "hinge_1_above_80deg": float(folded[:, 0].mean()),
    "hinge_2_above_80deg": float(folded[:, 1].mean()),
  }


def build() -> Any:
  states = np.load(folder("push_chain") / "states.npz")
  real = np.load(folder("push_chain") / "real.npz")
  fits = [r for r in _read(path("push_chain")) if r["reliable"] == "True"]
  rows = [
    _row("real pairs", real["objects"][:, 3:5]),
    _row(
      "real frames, every reliable fit", [[r["hinge_1"], r["hinge_2"]] for r in fits]
    ),
    _row("probe data", states["objects"][:, 3:5]),
  ]
  for source in ("rollout", "uniform"):
    rows.append(
      _row(f"probe data, {source}", states["objects"][states["source"] == source, 3:5])
    )
  # The goal shape, on the states and pairs that show it.
  seen = in_view("push_chain", "train", "goal_world")
  shown = in_view("push_chain", "real", "goal_world")
  rows += [
    _row("goal: real pairs", real["goals"][shown, 3:5]),
    _row("goal: real goals", np.unique(real["goals"][:, 3:5], axis=0)),
    _row("goal: probe data", states["goals"][seen, 3:5]),
  ]
  for source in ("rollout", "uniform"):
    rows.append(
      _row(
        f"goal: probe data, {source}",
        states["goals"][seen & (states["source"] == source), 3:5],
      )
    )
  return write_csv(OUTPUT.with_suffix(".csv"), [r for r in rows if r["states"]])


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Folded chains: real frames and probe data."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
