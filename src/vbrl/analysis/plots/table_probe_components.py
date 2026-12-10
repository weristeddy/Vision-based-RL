from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick, summary
from vbrl.analysis.probes import TARGETS, main_target

OUTPUT = output("features/probes", "table_probe_components")
PROBE = "linear"
SETS = (("sim_test", "held-out"), ("sim_twin", "twin"), ("real", "real"))
COMPONENTS = {
  "lift_cube": (("x", "mm"), ("y", "mm"), ("z", "mm"), ("position", "mm")),
  "push_t": (("x", "mm"), ("y", "mm"), ("position", "mm"), ("yaw", "deg")),
  "push_chain": (
    ("x", "mm"),
    ("y", "mm"),
    ("position", "mm"),
    ("yaw", "deg"),
    ("hinge_1", "deg"),
    ("hinge_2", "deg"),
    ("keypoint", "mm"),
  ),
}
LABEL = {
  "position": "Position",
  "keypoint": "Keypoints",
  "hinge_1": "Hinge 1",
  "hinge_2": "Hinge 2",
  "yaw": "Yaw",
}


def components(task: str) -> list[tuple[str, str]]:
  positions, angles = TARGETS[task][main_target(task)]
  known = {*positions, *angles, "position", "keypoint"}
  return [(name, unit) for name, unit in COMPONENTS[task] if name in known]


def rows(task: str) -> list[dict]:
  probes = [
    r
    for r in summary(task, "probes")
    if r.get("target") == main_target(task) and r["probe"] in (PROBE, "none")
  ]
  variants = style.variants_for({r["variant"] for r in probes})
  out = []
  for variant in [*variants, "mean baseline"]:
    for name, unit in components(task):
      measure = f"{name}_error_{unit}"
      for image_set, _ in SETS:
        if variant == "mean baseline":
          found = pick(probes, set="mean_baseline", measure=measure)
        else:
          found = pick(probes, variant=variant, set=image_set, measure=measure)
        if found is None:
          continue
        out.append(
          {
            "task": task,
            "variant": variant,
            "component": name,
            "unit": unit,
            "set": "twin and real" if variant == "mean baseline" else image_set,
            "mean": float(found["mean"]),
            "ci_low": float(found["ci_low"]),
            "ci_high": float(found["ci_high"]),
          }
        )
        if variant == "mean baseline":
          break
  return out


def _cell(table: list[dict], variant: str, component: str) -> str:
  found = {
    r["set"]: r["mean"]
    for r in table
    if (r["variant"], r["component"]) == (variant, component)
  }
  if variant == "mean baseline":
    value = found.get("twin and real")
    return "--" if value is None else f"{value:.0f}"
  return " / ".join(
    "--" if found.get(image_set) is None else f"{found[image_set]:.0f}"
    for image_set, _ in SETS
  )


def latex(tables: dict[str, list[dict]]) -> str:
  lines = []
  for task, table in tables.items():
    names = components(task)
    variants = list(dict.fromkeys(r["variant"] for r in table))
    header = " & ".join(f"{LABEL.get(n, n)} ({u})" for n, u in names)
    lines += [
      rf"% {style.TASKS[task].name}; cells: held-out / twin / real",
      r"\begin{tabular}{l" + "c" * len(names) + "}",
      r"\toprule",
      rf"Variant & {header} \\",
      r"\midrule",
    ]
    for variant in variants:
      if variant == "mean baseline":
        lines.append(r"\midrule")
        name = "Mean baseline"
      else:
        name = style.VARIANTS[variant].name
      cells = " & ".join(_cell(table, variant, n) for n, _ in names)
      lines.append(f"{name} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  tables = {task: rows(task) for task in FEATURE_TASKS}
  write_csv(path.with_suffix(".csv"), [r for t in tables.values() for r in t])
  path.with_suffix(".tex").write_text(latex(tables))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Linear probe error per pose component: held-out, twin, real."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
