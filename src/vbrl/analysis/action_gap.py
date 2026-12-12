from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from vbrl.analysis.behavior import TEACHERS, deployed, write_csv
from vbrl.analysis.control import teacher_id
from vbrl.analysis.dataset import folder
from vbrl.analysis.feature_analysis import (
  _read,
  _write,
  load_student,
  state_partners,
)
from vbrl.analysis.feature_summary import CI, _paired_ratio
from vbrl.analysis.plot_style import RESULTS, TASKS
from vbrl.analysis.stats import bootstrap_mean

OUT = RESULTS / "features" / "action_gap"
BATCH = 64


def _actions(policy: Any, data: dict, groups: tuple[str, ...]) -> Any:
  import torch
  from tensordict import TensorDict

  out = []
  for start in range(0, len(data[f"obs_{groups[0]}"]), BATCH):
    obs = {
      g: torch.as_tensor(data[f"obs_{g}"][start : start + BATCH], device="cuda:0")
      for g in groups
    }
    with torch.no_grad():
      out.append(
        policy(TensorDict(obs, batch_size=[len(obs[groups[0]])])).cpu().numpy()
      )
  return np.concatenate(out)


def _groups(data: dict) -> tuple[str, ...]:
  return tuple(k[4:] for k in data if k.startswith("obs_") and k != "obs_teacher")


def teacher_actions(task: str, data: dict) -> Any:
  # The State teacher on each twin's true state, the label the students learned.
  from vbrl.analysis.pairs import env_for, load_policy

  env = env_for(teacher_id(task), 1, 10.0)
  _, _, policy, _ = load_policy(env, teacher_id(task), TEACHERS[task])
  env.close()
  return _actions(policy, {"obs_actor": data["obs_teacher"]}, ("actor",))


def pair_rows(task: str) -> list[dict]:
  # Real image and twin with the same proprioception and goal (the twin's): the
  # students' mean actions; the twin of a random other trial as the normalizer, as
  # for r_real.
  real = dict(np.load(folder(task) / "real.npz"))
  twin = dict(np.load(folder(task) / "real_sim.npz"))
  trials = real["trial"].astype(str)
  partner = state_partners(trials)
  teacher = teacher_actions(task, twin)
  rows = []
  for variant, run in deployed(task).items():
    model = load_student(task, variant, run)
    groups = _groups(twin)
    on_real, on_twin = _actions(model, real, groups), _actions(model, twin, groups)
    gaps = {
      "real_twin": np.linalg.norm(on_real - on_twin, axis=1),
      "twin_twin": np.linalg.norm(on_twin - on_twin[partner], axis=1),
      "twin_teacher": np.linalg.norm(on_twin - teacher, axis=1),
    }
    for k in range(len(trials)):
      rows.append(
        {
          "task": task,
          "variant": variant,
          "pair": k,
          "partner": int(partner[k]),
          "trial": trials[k],
          "step": int(real["step"][k]),
          **{name: float(v[k]) for name, v in gaps.items()},
        }
      )
    print(f"{task} {variant}: done", flush=True)
  return rows


def summary(task: str, rows: list[dict]) -> list[dict]:
  out = []
  for variant in dict.fromkeys(r["variant"] for r in rows):
    mine = sorted(
      (r for r in rows if r["variant"] == variant), key=lambda r: int(r["pair"])
    )
    trials = [r["trial"] for r in mine]
    values = {
      k: np.array([float(r[k]) for r in mine])
      for k in ("real_twin", "twin_twin", "twin_teacher")
    }
    base = {"task": task, "variant": variant, "pairs": len(mine), "interval": CI}
    for name, v in values.items():
      mean, low, high = bootstrap_mean(v, trials)
      out.append(
        {
          **base,
          "measure": name,
          "mean": mean,
          "ci_low": low,
          "ci_high": high,
          "resampled": "trial",
        }
      )
    mean, low, high = _paired_ratio(values["real_twin"], values["twin_twin"], trials)
    out.append(
      {
        **base,
        "measure": "action_gap",
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "resampled": "trial, both together",
      }
    )
  return out


def paths(task: str) -> dict[str, Path]:
  return {
    "pairs": OUT / f"action_gap_pairs_{task}.csv.gz",
    "summary": OUT / f"action_gap_summary_{task}.csv",
  }


def main(argv: Any = None) -> None:
  parser = argparse.ArgumentParser(description="Action difference real against twin.")
  parser.add_argument("--task", choices=TASKS, action="append")
  parser.add_argument("--force", action="store_true")
  args = parser.parse_args(argv)
  for task in args.task or TASKS:
    path = paths(task)
    if args.force or not path["pairs"].is_file():
      _write(path["pairs"], pair_rows(task))
    print(write_csv(path["summary"], summary(task, _read(path["pairs"]))))


if __name__ == "__main__":
  main()


__all__ = ["pair_rows", "paths", "summary"]
