from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.dataset import folder
from vbrl.analysis.feature_analysis import _read, raw_paths
from vbrl.analysis.plots.common import output
from vbrl.analysis.probes import STATE_TARGETS, split

OUTPUT = output("features/probes", "table_coverage")
# Positions in units of 5 cm, angles as sin and cos.
SCALE_M = 0.05
CLOSE_QUANTILE = 90
# The pose each target embeds: the object's, or the goal's for the goal shape.
FIELD = {"goal_world": "goals"}
TARGET_SUFFIX = {"goal_world": ", goal"}


def _embed(task: str, objects: Any, gripper: Any) -> Any:
  objects = np.asarray(objects, dtype=float)
  parts = [objects[:, :2] / SCALE_M, np.asarray(gripper) / SCALE_M]
  if task != "lift_cube":
    angles = objects[:, 2:]
    parts += [np.sin(angles), np.cos(angles)]
  return np.concatenate(parts, 1)


def distances(task: str, target: str) -> tuple[Any, Any, Any, Any]:
  # Nearest training state of every held-out state and every twin: object pose
  # (chain shape included) and gripper center. A twin is close when its distance is
  # within the held-out states' 90th percentile.
  from scipy.spatial import cKDTree

  from vbrl.analysis.dataset import in_view
  from vbrl.analysis.pairs import gripper_centres

  field = FIELD.get(target, "objects")
  states = np.load(folder(task) / "states.npz")
  real = np.load(folder(task) / "real.npz")
  seen, shown = in_view(task, "train", target), in_view(task, "real", target)
  test = split(states["episode"])
  probe = _embed(task, states[field], states["ee_site"])
  twins = _embed(task, real[field], gripper_centres(real["joints"])[0])[shown]
  tree = cKDTree(probe[~test & seen])
  held, _ = tree.query(probe[test & seen])
  twin, _ = tree.query(twins)
  return np.flatnonzero(test & seen), held, twin, np.flatnonzero(shown)


def rows(task: str) -> list[dict]:
  return [r for target in STATE_TARGETS[task] for r in target_rows(task, target)]


def target_rows(task: str, target: str) -> list[dict]:
  path = raw_paths(task)["probes"]
  if not path.is_file():
    return []
  from vbrl.analysis.dataset import in_view

  index, held, twin, pairs = distances(task, target)
  hidden = tuple(int((~in_view(task, w, target)).sum()) for w in ("train", "real"))
  limit = np.percentile(held, CLOSE_QUANTILE)
  close = twin <= limit
  position = {int(k): i for i, k in enumerate(index)}
  found: dict = {}
  for r in _read(path):
    if (r["target"], r["probe"]) != (target, "linear"):
      continue
    if r["set"] in ("test", "real_sim"):
      found.setdefault((r["variant"], r["set"]), []).append(r)
  out = []
  for variant in style.variants_for({v for v, _ in found}, appendix=True):
    test = found[(variant, "test")]
    twins = sorted(found[(variant, "real_sim")], key=lambda r: int(r["pair"]))
    assert [int(r["pair"]) for r in twins] == pairs.tolist()
    error = np.array([float(r["position_error_mm"]) for r in twins])
    out.append(
      {
        "task": task,
        "target": target,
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
        "states_not_visible": hidden[0],
        "twins_not_visible": hidden[1],
      }
    )
  return out


def probe_data(task: str) -> list[dict]:
  # Per source of the probe data (student rollouts, uniform draws): the states, those
  # an IN_VIEW target drops, and the kept states in the training and held-out split.
  from vbrl.analysis.dataset import in_view

  states = np.load(folder(task) / "states.npz")
  test = split(states["episode"])
  out = []
  for target in STATE_TARGETS[task]:
    seen = in_view(task, "train", target)
    for source in ["all", *dict.fromkeys(states["variant"])]:
      mine = (
        np.ones(len(seen), bool) if source == "all" else states["variant"] == source
      )
      out.append(
        {
          "task": task,
          "target": target,
          "source": source,
          "states": int(mine.sum()),
          "not_visible": int((mine & ~seen).sum()),
          "kept": int((mine & seen).sum()),
          "kept_training": int((mine & seen & ~test).sum()),
          "kept_held_out": int((mine & seen & test).sum()),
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
      f"{style.TASKS[r['task']].name}{TARGET_SUFFIX.get(r['target'], '')} & "
      f"{style.VARIANTS[r['variant']].name} & {text} & "
      f"{100 * r['twins_close_share']:.0f}" + r" \\"
    )
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  write_csv(OUTPUT.with_suffix(".csv"), table)
  write_csv(
    output("features/probes", "probe_data_visibility").with_suffix(".csv"),
    [
      r
      for task in style.TASKS
      if (folder(task) / "states.npz").is_file()
      for r in probe_data(task)
    ],
  )
  OUTPUT.with_suffix(".tex").write_text("\n".join(lines))
  return OUTPUT.with_suffix(".tex")


def main(argv: Any = None) -> None:
  argparse.ArgumentParser(
    description="Linear probe error of twins near and far from the probe data."
  ).parse_args(argv)
  print(build())


if __name__ == "__main__":
  main()
