from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.feature_analysis import _read, raw_paths
from vbrl.analysis.plots.common import output
from vbrl.analysis.probes import main_target, split

OUTPUT = output("features/probes", "table_coverage")
# Positions in units of 5 cm, angles as sin and cos.
SCALE_M = 0.05
CLOSE_QUANTILE = 90


def _embed(task: str, objects: Any, gripper: Any) -> Any:
  objects = np.asarray(objects, dtype=float)
  parts = [objects[:, :2] / SCALE_M, np.asarray(gripper) / SCALE_M]
  if task != "lift_cube":
    angles = objects[:, 2:]
    parts += [np.sin(angles), np.cos(angles)]
  return np.concatenate(parts, 1)


def distances(task: str) -> tuple[Any, Any, Any]:
  # Nearest training state of every held-out state and every twin: object pose
  # (chain shape included) and gripper center. A twin is close when its distance is
  # within the held-out states' 90th percentile.
  from scipy.spatial import cKDTree

  from vbrl.analysis.pairs import gripper_centres

  states = np.load(folder(task) / "states.npz")
  real = np.load(folder(task) / "real.npz")
  test = split(states["episode"])
  probe = _embed(task, states["objects"], states["ee_site"])
  twins = _embed(task, real["objects"], gripper_centres(real["joints"])[0])
  tree = cKDTree(probe[~test])
  held, _ = tree.query(probe[test])
  twin, _ = tree.query(twins)
  return np.flatnonzero(test), held, twin


def rows(task: str) -> list[dict]:
  path = raw_paths(task)["probes"]
  if not path.is_file():
    return []
  index, held, twin = distances(task)
  limit = np.percentile(held, CLOSE_QUANTILE)
  close = twin <= limit
  position = {int(k): i for i, k in enumerate(index)}
  found: dict = {}
  for r in _read(path):
    if (r["target"], r["probe"]) != (main_target(task), "linear"):
      continue
    if r["set"] in ("test", "real_sim"):
      found.setdefault((r["variant"], r["set"]), []).append(r)
  out = []
  for variant in style.variants_for({v for v, _ in found}, appendix=True):
    test = found[(variant, "test")]
    twins = sorted(found[(variant, "real_sim")], key=lambda r: int(r["pair"]))
    error = np.array([float(r["position_error_mm"]) for r in twins])
    out.append(
      {
        "task": task,
        "variant": variant,
        "held_out_error_mm": float(
          np.mean([float(r["position_error_mm"]) for r in test])
        ),
        "twin_error_mm": float(error.mean()),
        "twin_close_error_mm": float(error[close].mean()) if close.any() else "",
        "twin_far_error_mm": float(error[~close].mean()) if (~close).any() else "",
        "twins_close_share": float(close.mean()),
        "held_out_distance_median": float(np.median(held)),
        "twin_distance_median": float(np.median(twin)),
        "close_limit": float(limit),
        "held_out_states": len(position),
        "twins": len(twin),
      }
    )
  return out


def build() -> Any:
  table = [r for task in style.TASKS for r in rows(task)]
  if not table:
    return None
  lines = [
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"Task & Variant & Held-out & Twins & Twins, close & Twins, far & Close (\%) \\",
    r"\midrule",
  ]
  for r in table:
    cells = [
      r["held_out_error_mm"],
      r["twin_error_mm"],
      r["twin_close_error_mm"],
      r["twin_far_error_mm"],
    ]
    text = " & ".join("--" if c == "" else f"{c:.0f}" for c in cells)
    lines.append(
      f"{style.TASKS[r['task']].name} & {style.VARIANTS[r['variant']].name} & {text} & "
      f"{100 * r['twins_close_share']:.0f}" + r" \\"
    )
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Linear probe error of twins near and far from the probe data."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
