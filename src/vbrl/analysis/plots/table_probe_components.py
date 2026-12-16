from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick, summary
from vbrl.analysis.probes import PROBES, STATE_TARGETS, TARGETS, main_target

OUTPUT = output("features/probes", "table_probe_components")
PROBE_LABEL = {"linear": "Linear", "knn": "kNN", "mlp": "MLP", "none": ""}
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


def components(task: str, target: str) -> list[tuple[str, str]]:
  positions, angles = TARGETS[task][target]
  known = {*positions, *angles, "position", "keypoint"}
  return [(name, unit) for name, unit in COMPONENTS[task] if name in known]


TARGET_LABEL = {"goal_world": "goal shape"}
BASELINE = {
  "sim_test": "mean_baseline_test",
  "sim_twin": "mean_baseline",
  "real": "mean_baseline",
}


def rows(task: str, target: str) -> list[dict]:
  probes = [r for r in summary(task, "probes") if r.get("target") == target]
  variants = style.variants_for({r["variant"] for r in probes})
  lines = [(probe, v) for probe in PROBES for v in variants] + [
    ("none", "mean baseline")
  ]
  out = []
  for probe, variant in lines:
    for name, unit in components(task, target):
      measure = f"{name}_error_{unit}"
      for image_set, _ in SETS:
        if probe == "none":
          found = pick(probes, set=BASELINE[image_set], measure=measure)
        else:
          found = pick(
            probes, probe=probe, variant=variant, set=image_set, measure=measure
          )
        if found is None:
          continue
        out.append(
          {
            "task": task,
            "target": target,
            "probe": probe,
            "variant": variant,
            "component": name,
            "unit": unit,
            "set": image_set,
            "mean": float(found["mean"]),
            "ci_low": float(found["ci_low"]),
            "ci_high": float(found["ci_high"]),
          }
        )
  return out


def _cell(table: list[dict], probe: str, variant: str, component: str) -> str:
  found = {
    r["set"]: r["mean"]
    for r in table
    if (r["probe"], r["variant"], r["component"]) == (probe, variant, component)
  }
  return " / ".join(
    "--" if found.get(image_set) is None else f"{found[image_set]:.0f}"
    for image_set, _ in SETS
  )


def latex(tables: dict[tuple[str, str], list[dict]]) -> str:
  lines = []
  for (task, target), table in tables.items():
    if not table:
      continue
    names = components(task, target)
    header = " & ".join(f"{LABEL.get(n, n)} ({u})" for n, u in names)
    title = style.TASKS[task].name
    if target != main_target(task):
      title += f", {TARGET_LABEL[target]}"
    lines += [
      rf"% {title}; cells: held-out / twin / real",
      r"\begin{tabular}{ll" + "c" * len(names) + "}",
      r"\toprule",
      rf"Probe & Variant & {header} \\",
    ]
    previous = None
    for probe, variant in dict.fromkeys((r["probe"], r["variant"]) for r in table):
      if probe != previous:
        lines.append(r"\midrule")
        previous = probe
      name = "Mean baseline" if probe == "none" else style.VARIANTS[variant].name
      cells = " & ".join(_cell(table, probe, variant, n) for n, _ in names)
      lines.append(f"{PROBE_LABEL[probe]} & {name} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  tables = {
    (task, target): rows(task, target)
    for task in FEATURE_TASKS
    for target in STATE_TARGETS[task]
  }
  write_csv(path.with_suffix(".csv"), [r for t in tables.values() for r in t])
  path.with_suffix(".tex").write_text(latex(tables))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Probe error per pose component: held-out, twin, real."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
