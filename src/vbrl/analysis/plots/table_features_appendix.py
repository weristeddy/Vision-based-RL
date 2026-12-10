from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import write_csv
from vbrl.analysis.plots.common import output
from vbrl.analysis.plots.features_common import FEATURE_TASKS, pick, summary
from vbrl.analysis.probes import TARGETS, main_target

OUTPUT = output("features", "table_features_appendix")
PROBE = "linear"
IMAGES = (("sim_twin", "Twin"), ("real", "Real"))
# Probe components in the order shown; a task shows those its target has.
COMPONENTS = (
  ("position", "position_error_mm", "Position (mm)"),
  ("yaw", "yaw_error_deg", "Yaw ($^\\circ$)"),
  ("hinge_1", "hinge_1_error_deg", "Hinge 1 ($^\\circ$)"),
  ("hinge_2", "hinge_2_error_deg", "Hinge 2 ($^\\circ$)"),
)
DISTANCES = (("r_real", r"$r_\mathrm{real}$"), ("D_real", r"$D_\mathrm{real}$"))
DISTANCES += (("D_state", r"$D_\mathrm{state}$"),)


def components(task: str) -> list[tuple[str, str, str]]:
  positions, angles = TARGETS[task][main_target(task)]
  return [c for c in COMPONENTS if c[0] == "position" or c[0] in angles]


def _value(row: dict | None) -> dict[str, float]:
  if row is None:
    return {}
  return {k: float(row[k]) for k in ("mean", "ci_low", "ci_high")}


def rows(task: str) -> list[dict]:
  probes = [
    r
    for r in summary(task, "probes")
    if r.get("target") == main_target(task) and r["probe"] == PROBE
  ]
  distance, jaccard = summary(task, "distance"), summary(task, "jaccard")
  variants = style.variants_for({r["variant"] for r in distance}, appendix=True)
  out = []
  for variant in variants:
    for image, _ in IMAGES:
      for name, measure, _ in components(task):
        found = pick(probes, variant=variant, set=image, measure=measure)
        out.append(
          {"task": task, "variant": variant, "measure": f"probe_{name}", "image": image}
          | _value(found)
        )
      found = pick(jaccard, variant=variant, image=image)
      out.append(
        {"task": task, "variant": variant, "measure": "jaccard", "image": image}
        | _value(found)
      )
    for name, _ in DISTANCES:
      found = pick(distance, variant=variant, measure=name)
      out.append(
        {"task": task, "variant": variant, "measure": name, "image": "pairs"}
        | _value(found)
      )
  return out


def _cell(
  table: list[dict], variant: str, measure: str, image: str, digits: int
) -> str:
  for r in table:
    if (r["variant"], r["measure"], r["image"]) == (variant, measure, image):
      if "mean" not in r:
        return "--"
      mean, low, high = r["mean"], r["ci_low"], r["ci_high"]
      return f"{mean:.{digits}f} \\scriptsize[{low:.{digits}f}, {high:.{digits}f}]"
  return "--"


def latex(tables: dict[str, list[dict]]) -> str:
  lines = []
  for task, table in tables.items():
    parts = components(task)
    columns = len(parts) + 1 + len(DISTANCES)
    header = " & ".join(
      [label for _, _, label in parts] + ["Jaccard"] + [n for _, n in DISTANCES]
    )
    lines += [
      rf"% {style.TASKS[task].name}; mean [bootstrap 95 % CI over trials]",
      r"\begin{tabular}{ll" + "c" * columns + "}",
      r"\toprule",
      rf"Variant & Image & {header} \\",
      r"\midrule",
    ]
    for variant in dict.fromkeys(r["variant"] for r in table):
      for k, (image, label) in enumerate(IMAGES):
        cells = [_cell(table, variant, f"probe_{n}", image, 0) for n, _, _ in parts] + [
          _cell(table, variant, "jaccard", image, 2)
        ]
        cells += [
          _cell(table, variant, n, "pairs", 2) if k == 0 else "" for n, _ in DISTANCES
        ]
        name = style.VARIANTS[variant].name if k == 0 else ""
        lines.append(f"{name} & {label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
  return "\n".join(lines)


def build(path: Path = OUTPUT) -> Path:
  tables = {task: rows(task) for task in FEATURE_TASKS}
  write_csv(path.with_suffix(".csv"), [r for t in tables.values() for r in t])
  path.with_suffix(".tex").write_text(latex(tables))
  return path.with_suffix(".tex")


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(
    description="Every feature measure per variant with CIs (appendix)."
  )
  parser.add_argument("--output", type=Path, default=OUTPUT)
  print(build(parser.parse_args(argv).output))


if __name__ == "__main__":
  main()
