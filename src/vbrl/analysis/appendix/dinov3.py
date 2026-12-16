from __future__ import annotations

from statistics import fmean, stdev
from typing import Any

import numpy as np

from vbrl.analysis import plot_style as style
from vbrl.analysis.appendix.common import (
  OUT,
  latex_table,
  task_name,
  variant_name,
  write,
)
from vbrl.analysis.behavior import read_csv, write_csv
from vbrl.analysis.plots.common import OUTCOME, SUCCESS, mean_std, real, seeds, sim
from vbrl.analysis.plots.features_common import pick, summary

TASKS = ("push_t", "push_chain")
VARIANTS = ("DinoV2ViTS14-AfaFull6", "DinoV3ViTS16-AfaFull6")


def rows() -> list[dict]:
  # As table_main (Table 5.1): sim per seed in the training distribution, real per
  # trial; the linear probe's position error on twins and real frames.
  out = []
  for task in TASKS:
    values, trials, probes = sim(task), real(task), summary(task, "probes")
    for variant in VARIANTS:
      success = mean_std(seeds(values, variant, "training", SUCCESS[task]))
      overlap = mean_std(seeds(values, variant, "training", OUTCOME[task]))
      runs = [t for t in trials if t["variant"] == variant]
      final = [100 * float(t["final_overlap"]) for t in runs]
      row = {
        "task": task,
        "variant": variant,
        "seeds": len(seeds(values, variant, "training", SUCCESS[task])),
        "sim_success_mean": 100 * success[0],
        "sim_success_std": 100 * success[1],
        "sim_overlap_mean": 100 * overlap[0],
        "sim_overlap_std": 100 * overlap[1],
        "real_successes": sum(t["success"] == "True" for t in runs),
        "real_trials": len(runs),
        "real_overlap_mean": fmean(final),
        "real_overlap_std": stdev(final),
      }
      for name, where in (("twin", "sim_twin"), ("real", "real")):
        found = pick(
          probes,
          target=next(iter(_targets(task))),
          variant=variant,
          probe="linear",
          set=where,
          measure="position_error_mm",
        )
        row[f"probe_{name}_mm"] = float(found["mean"])
      out.append(row)
  return out


def _targets(task: str) -> Any:
  from vbrl.analysis.probes import main_target

  return (main_target(task),)


def check(table: list[dict]) -> list[str]:
  # DINOv2 + AFA must equal Table 5.1 (table_main.csv).
  main = read_csv(style.RESULTS / "behavior" / "table_main.csv")
  notes = []
  for r in table:
    if r["variant"] != VARIANTS[0]:
      continue
    m = next(x for x in main if x["task"] == r["task"] and x["variant"] == r["variant"])
    for ours, theirs in (
      ("sim_success_mean", "sim_success_mean"),
      ("sim_success_std", "sim_success_std"),
      ("sim_overlap_mean", "sim_overlap_mean"),
      ("real_successes", "real_successes"),
      ("real_overlap_mean", "real_mean_overlap"),
    ):
      if not np.isclose(float(r[ours]), float(m[theirs])):
        notes.append(f"{r['task']} {ours}: {r[ours]} against Table 5.1 {m[theirs]}")
  return notes


def table() -> Any:
  data = rows()
  notes = check(data)
  write_csv(OUT / "table_dinov3.csv", data)
  body = []
  for r in data:
    body.append(
      [
        task_name(r["task"]),
        variant_name(r["variant"]),
        f"{r['sim_success_mean']:.1f} $\\pm$ {r['sim_success_std']:.1f}",
        f"{r['sim_overlap_mean']:.1f} $\\pm$ {r['sim_overlap_std']:.1f}",
        f"{r['real_successes']} / {r['real_trials']}",
        f"{r['real_overlap_mean']:.1f} $\\pm$ {r['real_overlap_std']:.1f}",
        f"{r['probe_twin_mm']:.0f}",
        f"{r['probe_real_mm']:.0f}",
      ]
    )
  caption = (
    "DINOv3 + AFA against DINOv2 + AFA in the pushing tasks, from the same files as "
    "Table 5.1 and the probe results. Sim success and sim final overlap: the training "
    "distribution, mean $\\pm$ std over the three seeds. Real: successes of the 15 "
    "trials of the deployed seed and their final overlap, mean $\\pm$ std over the "
    "trials. Probe: the linear probe's position error of the deployed seed's "
    "features, in mm, on the twins and on the real frames."
  )
  header = [
    "Task",
    "Variant",
    r"Sim success (\%)",
    r"Sim overlap (\%)",
    "Real successes",
    r"Real overlap (\%)",
    "Probe twin",
    "Probe real",
  ]
  text = latex_table("llcccccc", header, body, caption, "tab:dinov3", rules=(2,))
  text += "".join(f"% MISMATCH {n}\n" for n in notes)
  return write("table_dinov3", text), notes


def figure() -> Any:
  from matplotlib.lines import Line2D

  from vbrl.analysis.plots.fig_learning_curves import (
    HEIGHT_CM,
    Y_LABEL,
    Y_LIMITS,
    Y_TICKS,
    curves,
  )

  plt = style.setup()
  figure, axes = plt.subplots(
    1,
    len(TASKS),
    figsize=(style.FULL_WIDTH * 2 / 3, HEIGHT_CM * style.CM),
    sharey=True,
    layout="constrained",
  )
  table = []
  for axis, letter, task in zip(axes, "ab", TASKS, strict=True):
    data, teacher = curves(task, VARIANTS)
    table += data
    for variant in VARIANTS:
      part = [r for r in data if r["variant"] == variant]
      x = np.array([r["iteration"] for r in part])
      mean = np.array([r["mean"] for r in part])
      std = np.array([r["std"] for r in part])
      color = style.VARIANTS[variant].color
      axis.fill_between(
        x, mean - std, mean + std, color=color, alpha=style.BAND_ALPHA, lw=0
      )
      axis.plot(x, mean, color=color, lw=style.CURVE_WIDTH)
    if teacher is not None:
      axis.axhline(teacher, zorder=1, **style.TEACHER_LINE)
    style.panel_label(axis, letter, task_name(task))
    style.clean_axes(axis)
    axis.set_ylim(*Y_LIMITS)
    axis.set_yticks(Y_TICKS)
    axis.set_ylabel(Y_LABEL[task])
    axis.yaxis.set_tick_params(labelleft=True)
    axis.set_xlabel("Distillation iteration")
    axis.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if v else "0")
  handles = [
    Line2D([], [], color=style.VARIANTS[v].color, lw=2.0, label=variant_name(v))
    for v in VARIANTS
  ]
  handles.append(Line2D([], [], label="Teacher", **style.TEACHER_LINE))
  figure.legend(handles=handles, loc="outside upper center", ncol=3)
  write_csv(OUT / "fig_dinov3.csv", table)
  return style.save(figure, OUT / "fig_dinov3.pdf")


def build() -> list:
  path, notes = table()
  for n in notes:
    print("mismatch:", n)
  return [path, figure()]


__all__ = ["build", "rows"]
