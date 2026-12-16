from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import write_csv
from vbrl.analysis.feature_analysis import _read, raw_paths
from vbrl.analysis.plot_style import RESULTS, TASKS
from vbrl.analysis.probes import CHAIN, TARGETS
from vbrl.analysis.stats import LEVEL, RESAMPLES, SEED, bootstrap_mean

CI = f"bootstrap {LEVEL:.0%} percentile CI, {RESAMPLES} resamples"


SUMMARY = {
  "probes": "probe_summary",
  "distance": "distance_summary",
  "jaccard": "jaccard_summary",
}


def summary_path(task: str, kind: str) -> Path:
  return raw_paths(task)[kind].parent / f"{SUMMARY[kind]}_{task}.csv"


def _paired_ratio(a: Any, b: Any, groups: Any) -> tuple[float, float, float]:
  labels, index = np.unique(np.asarray(groups), return_inverse=True)
  sums_a = np.bincount(index, weights=np.asarray(a, float), minlength=len(labels))
  sums_b = np.bincount(index, weights=np.asarray(b, float), minlength=len(labels))
  pick = np.random.default_rng(SEED).integers(
    0, len(labels), size=(RESAMPLES, len(labels))
  )
  draws = sums_a[pick].sum(1) / sums_b[pick].sum(1)
  low, high = np.quantile(draws, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
  return float(np.sum(a) / np.sum(b)), float(low), float(high)


SETS = {
  "sim_test": ("test", "episode"),
  "sim_twin": ("real_sim", "trial"),
  "real": ("real", "trial"),
  "mean_baseline": ("mean_baseline", "trial"),
  "mean_baseline_test": ("mean_baseline_test", "episode"),
}


def probes(task: str) -> list[dict]:
  rows = _read(raw_paths(task)["probes"])
  out = []
  for target, (positions, angles) in TARGETS[task].items():
    measures = [
      *(f"{c}_error_mm" for c in positions),
      "position_error_mm",
      *(f"{c}_error_deg" for c in angles),
      *(["keypoint_error_mm"] if (positions, angles) == CHAIN else []),
    ]
    mine = [r for r in rows if r["target"] == target]
    for variant, probe in dict.fromkeys(
      (r["variant"], r["probe"]) for r in mine if r["probe"] != "none"
    ):
      subsets = {
        name: [
          r
          for r in mine
          if r["variant"] == variant
          and r["set"] == raw
          and r["probe"] in (probe, "none")
        ]
        for name, (raw, _) in SETS.items()
      }
      base = {"task": task, "variant": variant, "target": target, "probe": probe}
      for name, part in subsets.items():
        group = SETS[name][1]
        for measure in measures:
          values = [float(r[measure]) for r in part]
          mean, low, high = bootstrap_mean(values, [r[group] for r in part])
          out.append(
            {
              **base,
              "set": name,
              "measure": measure,
              "mean": mean,
              "ci_low": low,
              "ci_high": high,
              "median": float(np.median(values)),
              "images": len(values),
              "groups": len({r[group] for r in part}),
              "resampled": group,
              "interval": CI,
            }
          )
      a, b = subsets["real"], subsets["sim_twin"]
      mean, low, high = _paired_ratio(
        [float(r["position_error_mm"]) for r in a],
        [float(r["position_error_mm"]) for r in b],
        [r["trial"] for r in a],
      )
      out.append(
        {
          **base,
          "set": "real / sim_twin",
          "measure": "position_error_ratio",
          "mean": mean,
          "ci_low": low,
          "ci_high": high,
          "images": len(a),
          "groups": len({r["trial"] for r in a}),
          "resampled": "trial, real and twin together",
          "interval": CI,
        }
      )
  return out


def distance(task: str) -> list[dict]:
  rows = _read(raw_paths(task)["distance"])
  out = []
  for variant in dict.fromkeys(r["variant"] for r in rows):
    part = {
      kind: sorted(
        (r for r in rows if r["variant"] == variant and r["kind"] == kind),
        key=lambda r: int(r["pair"]),
      )
      for kind in ("state", "real")
    }
    values = {k: [float(r["cosine_distance"]) for r in v] for k, v in part.items()}
    trials = [r["trial"] for r in part["real"]]
    for name, kind in (("D_state", "state"), ("D_real", "real")):
      mean, low, high = bootstrap_mean(values[kind], trials)
      out.append(
        {
          "task": task,
          "variant": variant,
          "measure": name,
          "mean": mean,
          "ci_low": low,
          "ci_high": high,
          "pairs": len(values[kind]),
          "resampled": "trial",
          "interval": CI,
        }
      )
    mean, low, high = _paired_ratio(values["real"], values["state"], trials)
    out.append(
      {
        "task": task,
        "variant": variant,
        "measure": "r_real",
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "pairs": len(values["real"]),
        "resampled": "trial, D_real and D_state together",
        "interval": CI,
      }
    )
  return out


def jaccard(task: str) -> list[dict]:
  rows = _read(raw_paths(task)["jaccard"])
  out = []
  for variant in dict.fromkeys(r["variant"] for r in rows):
    for image in ("sim_twin", "real"):
      part = [r for r in rows if r["variant"] == variant and r["image"] == image]
      mean, low, high = bootstrap_mean(
        [float(r["jaccard"]) for r in part], [r["trial"] for r in part]
      )
      out.append(
        {
          "task": task,
          "variant": variant,
          "image": image,
          "mean": mean,
          "ci_low": low,
          "ci_high": high,
          "images": len(part),
          "resampled": "trial",
          "interval": CI,
        }
      )
  return out


def pairs(task: str) -> list[dict]:
  from vbrl.analysis.behavior import read_csv

  rows = read_csv(RESULTS / "features" / f"pairs_{task}.csv")
  reasons = {
    "fit_unreliable": lambda r: r["reason"].startswith("object fit"),
    "out_of_view": lambda r: r["reason"] == "object out of view",
    "iou_below_threshold": lambda r: r["reason"].startswith("object IoU"),
    "beyond_home": lambda r: r["reason"] == "arm beyond home distance",
  }
  # The pairs in kept order (real.npz); an IN_VIEW target also needs its part.
  from vbrl.analysis.dataset import in_view
  from vbrl.analysis.probes import IN_VIEW

  views = {t: in_view(task, "real", t) for t in TARGETS[task] if t in IN_VIEW}
  index = 0
  for r in rows:
    if r["kept"] == "True":
      for target, shown in views.items():
        r[f"{target}_shown"] = bool(shown[index])
      index += 1
  out = []
  groups: dict[tuple, list] = {}
  for r in rows:
    variant, goal = r["trial"].split("/")[1], r["trial"].split("/")[0]
    groups.setdefault((variant, goal), []).append(r)
    groups.setdefault((variant, "all"), []).append(r)
    groups.setdefault(("all", "all"), []).append(r)
  for (variant, goal), part in groups.items():
    kept = [r for r in part if r["kept"] == "True"]
    row = {
      "task": task,
      "variant": variant,
      "goal": goal,
      "trials": len({r["trial"] for r in part}),
      "candidate_frames": len(part),
      **{name: sum(map(test, part)) for name, test in reasons.items()},
      "kept_pairs": len(kept),
      "trials_with_pairs": len({r["trial"] for r in kept}),
    }
    for target in views:
      shown = [r for r in kept if r[f"{target}_shown"]]
      row[f"{target}_not_visible"] = len(kept) - len(shown)
      row[f"{target}_kept_pairs"] = len(shown)
      row[f"{target}_trials_with_pairs"] = len({r["trial"] for r in shown})
    out.append(row)
  return sorted(out, key=lambda r: (r["variant"] == "all", r["variant"], r["goal"]))


def summarise(task: str) -> list[Path]:
  written = [
    write_csv(
      RESULTS / "features" / f"pairs_summary_{task}.csv",
      pairs(task),
    )
  ]
  for kind, compute in (
    ("probes", probes),
    ("distance", distance),
    ("jaccard", jaccard),
  ):
    if raw_paths(task)[kind].is_file():
      written.append(write_csv(summary_path(task, kind), compute(task)))
  return written


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Feature measure summaries with CIs.")
  parser.add_argument("--task", choices=TASKS, action="append")
  for task in parser.parse_args(argv).task or TASKS:
    for path in summarise(task):
      print(path)


if __name__ == "__main__":
  main()


__all__ = ["distance", "jaccard", "probes", "summarise", "summary_path"]
