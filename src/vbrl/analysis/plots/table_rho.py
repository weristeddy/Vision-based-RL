from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import HELD_OUT, SCENE_LABELS, output
from vbrl.analysis.plots.predictors import SIM_SCENES, rows
from vbrl.analysis.stats import LEVEL, RESAMPLES, SEED, spearman

OUTPUT = output("prediction", "table_rho")
TASKS = tuple(style.TASKS)
# The real outcome, oriented so that larger is better.
OUTCOME = {
  "lift_cube": ("real_mean_final_distance_cm", -1),
  "push_t": ("real_mean_final_overlap", 1),
  "push_chain": ("real_mean_final_overlap", 1),
}
SIM_OUTCOME = "Sim success / overlap"
MEASURES = (
  *(
    ("simulation", f"sim_{s}", f"{SIM_OUTCOME}, {SCENE_LABELS[s].lower()}", "higher")
    for s in SIM_SCENES
  ),
  *(
    (
      "simulation",
      f"sim_{s}_deployed",
      f"{SIM_OUTCOME}, {SCENE_LABELS[s].lower()}, deployed seed",
      "higher",
    )
    for s in SIM_SCENES
  ),
  *(
    ("simulation", f"sim_{s}", f"{SIM_OUTCOME}, {SCENE_LABELS[s].lower()}", "higher")
    for s in HELD_OUT["push_t"]
  ),
  ("simulation", "probe_error_sim_test_mm", "Probe error, simulated test", "lower"),
  ("simulation", "probe_error_sim_twin_mm", "Probe error, twins", "lower"),
  ("simulation", "jaccard_sim_twin", "Jaccard, twins", "higher"),
  ("real", "probe_error_real_mm", "Probe error, real", "lower"),
  ("real", "probe_error_ratio_real_twin", "Probe error real / twin", "lower"),
  ("real", "D_real", "$D_\\mathrm{real}$", "lower"),
  ("real", "D_state", "$D_\\mathrm{state}$", "higher"),
  ("real", "r_real", "$r_\\mathrm{real}$", "lower"),
  ("real", "jaccard_real", "Jaccard, real", "higher"),
  ("real", "action_gap", "Action gap", "lower"),
)


def _value(row: dict, key: str) -> float:
  value = row.get(key, "")
  return float("nan") if value in ("", None) else float(value)


def oriented(table: list[dict], task: str, key: str, better: str) -> tuple:
  column, sign = OUTCOME[task]
  sign_x = 1 if better == "higher" else -1
  main = [r for r in table if r["task"] == task and not r["appendix_only"]]
  x = np.array([sign_x * _value(r, key) for r in main])
  y = np.array([sign * _value(r, column) for r in main])
  keep = ~(np.isnan(x) | np.isnan(y))
  return x[keep], y[keep]


def _ranked_r(groups: list[tuple]) -> float:
  from scipy.stats import rankdata

  x = np.concatenate([rankdata(gx) for gx, _ in groups])
  y = np.concatenate([rankdata(gy) for _, gy in groups])
  if np.ptp(x) == 0 or np.ptp(y) == 0:
    return float("nan")
  return float(np.corrcoef(x, y)[0, 1])


def pooled(groups: list[tuple]) -> tuple[float, float, float, int]:
  # Spearman over the within-task ranks; the bootstrap resamples the variants of
  # each task separately and ranks them again.
  groups = [g for g in groups if len(g[0]) >= 3 and np.ptp(g[0]) > 0]
  if not groups:
    return float("nan"), float("nan"), float("nan"), 0
  rho = _ranked_r(groups)
  rng = np.random.default_rng(SEED)
  draws = []
  for _ in range(RESAMPLES):
    resampled = []
    for x, y in groups:
      pick = rng.integers(0, len(x), len(x))
      resampled.append((x[pick], y[pick]))
    value = _ranked_r(resampled)
    if not math.isnan(value):
      draws.append(value)
  low, high = np.quantile(draws, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
  return rho, float(low), float(high), len(draws)


def table() -> list[dict]:
  predictors = [row for task in TASKS for row in rows(task)]
  out = []
  for group, key, label, better in MEASURES:
    row: dict[str, Any] = {
      "group": group,
      "measure": label,
      "column": key,
      "better": better,
    }
    groups = []
    for task in TASKS:
      x, y = oriented(predictors, task, key, better)
      groups.append((x, y))
      rho, low, high, kept = spearman(x, y)
      row |= {
        f"{task}_rho": rho,
        f"{task}_ci_low": low,
        f"{task}_ci_high": high,
        f"{task}_variants": len(x),
        f"{task}_resamples_kept": kept,
      }
    rho, low, high, kept = pooled(groups)
    row |= {
      "pooled_rho": rho,
      "pooled_ci_low": low,
      "pooled_ci_high": high,
      "pooled_variants": sum(len(x) for x, _ in groups if len(x) >= 3),
      "pooled_resamples_kept": kept,
    }
    row["note"] = (
      "Spearman rho with the real outcome (Cube Lifting: mean final distance, "
      "pushing: mean final overlap), both oriented so that positive means the "
      "measure ranks the variants like the real outcome; main variants; bootstrap "
      "95% percentile CI over variants, 1000 resamples; pooled over within-task ranks"
    )
    out.append(row)
  return out


def _cell(row: dict, prefix: str) -> str:
  rho = row[f"{prefix}_rho"]
  if math.isnan(rho):
    return "--"
  low, high = row[f"{prefix}_ci_low"], row[f"{prefix}_ci_high"]
  return f"${rho:.2f}$ \\scriptsize[${low:.2f}$, ${high:.2f}$]".replace("-", "{-}")


def latex(rows_: list[dict]) -> str:
  names = [style.TASKS[t].name for t in TASKS]
  lines = [
    r"\begin{tabular}{l" + "c" * (len(TASKS) + 1) + "}",
    r"\toprule",
    "Measure & " + " & ".join(names) + r" & Pooled \\",
    r"\midrule",
  ]
  for i, group in enumerate(("simulation", "real")):
    if i:
      lines.append(r"\midrule")
    lines.append(
      rf"\multicolumn{{{len(TASKS) + 2}}}{{l}}{{\textit{{{group.capitalize()}"
      r" measures}} \\"
    )
    for row in (r for r in rows_ if r["group"] == group):
      cells = [_cell(row, t) for t in (*TASKS, "pooled")]
      lines.append(f"{row['measure']} & " + " & ".join(cells) + r" \\")
  lines += [r"\bottomrule", r"\end{tabular}", ""]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  found = table()
  write_csv(path.with_suffix(".csv"), found)
  path.with_suffix(".tex").write_text(latex(found))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Spearman rho of every measure.")
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()


__all__ = ["MEASURES", "OUTCOME", "build", "table"]
