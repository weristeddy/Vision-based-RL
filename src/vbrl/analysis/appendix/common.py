from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vbrl.analysis import plot_style as style
from vbrl.analysis.behavior import OUT as BEHAVIOR
from vbrl.analysis.behavior import TEACHERS, read_csv

OUT = style.RESULTS / "appendix"
CACHE = style.ANALYSIS.parent / "appendix" / "wandb"
REFERENCES = style.ANALYSIS.parent / "appendix" / "references"
PROJECT = "eduard-nicolae-robot-learning/mjlab"
TASKS = ("lift_cube", "push_t", "push_chain")
VARIANTS = style.MAIN_VARIANTS
E2E_GROUP = r"^e2e-scratch-cnn_"


def task_name(task: str) -> str:
  return style.TASKS[task].name


def variant_name(variant: str) -> str:
  return "Teacher" if variant == "Teacher" else style.VARIANTS[variant].name


def run(run_id: str) -> dict:
  # Config, scalar summary and metadata of one W&B run, cached as JSON.
  path = CACHE / f"{run_id}.json"
  if not path.is_file():
    import wandb

    found = wandb.Api(timeout=120).run(f"{PROJECT}/{run_id}")
    summary = {
      k: v
      for k, v in found.summary._json_dict.items()
      if isinstance(v, int | float | str | bool)
    }
    data = {
      "id": found.id,
      "name": found.name,
      "group": found.group,
      "state": found.state,
      "created_at": found.created_at,
      "tags": list(found.tags),
      "config": dict(found.config),
      "summary": summary,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=str))
  return json.loads(path.read_text())


def group_runs(pattern: str) -> list[str]:
  # Run ids whose group matches, cached once per pattern.
  path = CACHE / "groups.json"
  groups = json.loads(path.read_text()) if path.is_file() else {}
  if pattern not in groups:
    import wandb

    found = wandb.Api(timeout=120).runs(
      PROJECT, filters={"group": {"$regex": pattern}}, per_page=500
    )
    groups[pattern] = sorted(r.id for r in found if r.state == "finished")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(groups, indent=1))
  return groups[pattern]


def teacher_seeds(task: str) -> list[str]:
  return group_runs("^" + run(TEACHERS[task])["group"] + "$")


def students(task: str) -> list[dict]:
  # The final students: every seed of every variant, as the training-time table.
  rows = read_csv(BEHAVIOR / f"training_time_{task}.csv")
  return [r for r in rows if r["variant"] != "Teacher"]


def representative(task: str, variant: str) -> dict:
  return run(next(r["run"] for r in students(task) if r["variant"] == variant))


def value(config: dict, path: str) -> Any:
  for key in path.split("."):
    config = config[key]
  return config


def latex_table(
  columns: str,
  header: list[str],
  rows: list[list[str]],
  caption: str,
  label: str,
  rules: tuple[int, ...] = (),
) -> str:
  lines = [
    "% Caption draft: " + caption,
    rf"% \label{{{label}}}",
    r"{\small",
    rf"\begin{{tabular}}{{{columns}}}",
    r"\toprule",
    " & ".join(header) + r" \\",
    r"\midrule",
  ]
  for k, row in enumerate(rows):
    if k in rules:
      lines.append(r"\midrule")
    lines.append(" & ".join(row) + r" \\")
  lines += [r"\bottomrule", r"\end{tabular}", "}", ""]
  return "\n".join(lines)


def write(name: str, text: str) -> Path:
  path = OUT / f"{name}.tex"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  return path


def number(v: Any, digits: int | None = None) -> str:
  if isinstance(v, bool) or v is None:
    return str(v)
  if isinstance(v, int) or (isinstance(v, float) and v.is_integer() and digits is None):
    return f"{int(v):,}".replace(",", "{,}")
  if digits is not None:
    return f"{v:.{digits}f}"
  text = f"{v:.6g}"
  if "e" in text:
    mantissa, exponent = text.split("e")
    return rf"${mantissa} \cdot 10^{{{int(exponent)}}}$"
  return text


__all__ = [
  "OUT",
  "PROJECT",
  "REFERENCES",
  "TASKS",
  "VARIANTS",
  "group_runs",
  "latex_table",
  "number",
  "representative",
  "run",
  "students",
  "task_name",
  "teacher_seeds",
  "value",
  "variant_name",
  "write",
]
