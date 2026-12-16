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


def canonical(config: Any) -> Any:
  # Config content without what differs between identical runs: key order, object
  # addresses (spec_fn), module paths moved in refactors, empty or missing fields.
  if isinstance(config, dict):
    out = {
      k: canonical(v)
      for k, v in sorted(config.items())
      if k not in SEED_FIELDS and k != "spec_fn"
    }
    return {k: v for k, v in out.items() if v is not None}
  if isinstance(config, list):
    return [canonical(v) for v in config] or None
  if isinstance(config, str) and config.startswith("vbrl.tasks."):
    return config.rsplit(".", 1)[-1]
  return config


SEED_FIELDS = (
  "seed",
  "run_name",
  "wandb_tags",
  "resume",
  "load_run",
  "global_rank",
  "local_rank",
  "log_dir",
)


def teacher_seeds(task: str) -> list[str]:
  # Every finished run of the teacher's state task whose configs equal the deployed
  # teacher's up to the seed: the seeds may sit in other W&B groups.
  path = CACHE / "teacher_seeds.json"
  found = json.loads(path.read_text()) if path.is_file() else {}
  if task not in found:
    import wandb

    name = style.TASKS[task].wandb + "-State-Trossen$"
    candidates = wandb.Api(timeout=120).runs(
      PROJECT, filters={"display_name": {"$regex": name}}, per_page=500
    )
    base = run(TEACHERS[task])["config"]
    reference = canonical({k: base[k] for k in ("train_cfg", "env_cfg")})
    found[task] = sorted(
      r.id
      for r in candidates
      if r.state == "finished"
      and canonical({k: run(r.id)["config"].get(k) for k in ("train_cfg", "env_cfg")})
      == reference
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(found, indent=1))
  return found[task]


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
