from __future__ import annotations

import ast
import dataclasses
import json
import math
import re
from typing import Any

from vbrl.analysis.appendix.common import (
  REFERENCES,
  TASKS,
  VARIANTS,
  latex_table,
  number,
  representative,
  run,
  students,
  task_name,
  teacher_seeds,
  variant_name,
  write,
)
from vbrl.analysis.behavior import TEACHERS

MARK = r"\textsuperscript{*}"
# Each task's reference: MJLab's lift-cube example for Cube Lifting, ManiSkill3's PPO
# baseline as its examples run Push-T for the pushing tasks.
REFERENCE = {"lift_cube": "mjlab", "push_t": "maniskill", "push_chain": "maniskill"}


def mjlab() -> dict:
  from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg

  return dataclasses.asdict(yam_lift_cube_ppo_runner_cfg())


def maniskill() -> dict:
  # ppo.py's Args defaults with the Push-T line of examples.sh, at the pinned commit.
  source = (REFERENCES / "maniskill_ppo.py").read_text()
  tree = ast.parse(source)
  args = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Args")
  values = {
    n.target.id: ast.literal_eval(n.value)
    for n in args.body
    if isinstance(n, ast.AnnAssign)
    and n.value is not None
    and isinstance(n.target, ast.Name)
  }
  script = (REFERENCES / "maniskill_examples.sh").read_text().replace("\\\n", " ")
  line = next(
    s for s in script.splitlines() if s.startswith("python ppo.py") and "PushT-v1" in s
  )
  for key, raw in re.findall(r"--([\w-]+)=(\S+)", line):
    key = key.replace("-", "_")
    values[key] = (
      ast.literal_eval(raw.strip('"').replace("_", "")) if key != "env_id" else raw
    )
  values["num_iterations"] = values["total_timesteps"] // (
    values["num_envs"] * values["num_steps"]
  )
  agent = source[source.index("self.actor_mean") : source.index("self.actor_logstd")]
  # The output layer's width is the action dimension, not a literal.
  values["hidden"] = [int(h) for h in re.findall(r"nn\.Linear\([^,]+, (\d+)\)", agent)]
  values["activation"] = "tanh" if "nn.Tanh()" in agent else "?"
  log_std = re.search(r"self\.actor_logstd = nn\.Parameter\(.*\* (-?[\d.]+)\)", source)
  values["init_std"] = math.exp(float(log_std.group(1)))
  values["clip_actions"] = "action space" if "def clip_action" in source else "none"
  values["sha"] = json.loads((REFERENCES / "maniskill_ppo.json").read_text())["sha"]
  return values


def teacher_config(task: str) -> tuple[dict, list[str], list[str]]:
  # The deployed teacher's train config; every seed of its group must agree on it.
  seeds = teacher_seeds(task)
  base = run(TEACHERS[task])["config"]
  differ = []
  for other in seeds:
    cfg = run(other)["config"]
    for key in ("algorithm", "actor", "critic", "num_steps_per_env", "max_iterations"):
      if cfg["train_cfg"][key] != base["train_cfg"][key]:
        differ.append(f"{other}: {key}")
  return base, seeds, differ


def _envs(cfg: dict) -> int:
  return (
    cfg["env_cfg"]["scene"]["num_envs"] * cfg["train_cfg"]["multi_gpu"]["world_size"]
  )


def _net(model: dict) -> str:
  return (
    r"$\times$".join(str(h) for h in model["hidden_dims"]) + f", {model['activation']}"
  )


TEACHER_ROWS = (
  # label, ours(cfg), mjlab(ref), maniskill(ref)
  (
    "Discount $\\gamma$",
    lambda c: c["train_cfg"]["algorithm"]["gamma"],
    lambda m: m["algorithm"]["gamma"],
    lambda s: s["gamma"],
  ),
  (
    "GAE $\\lambda$",
    lambda c: c["train_cfg"]["algorithm"]["lam"],
    lambda m: m["algorithm"]["lam"],
    lambda s: s["gae_lambda"],
  ),
  (
    "Learning rate",
    lambda c: c["train_cfg"]["algorithm"]["learning_rate"],
    lambda m: m["algorithm"]["learning_rate"],
    lambda s: s["learning_rate"],
  ),
  (
    "Learning-rate schedule",
    lambda c: c["train_cfg"]["algorithm"]["schedule"],
    lambda m: m["algorithm"]["schedule"],
    lambda s: "annealed" if s["anneal_lr"] else "fixed",
  ),
  (
    "Clip $\\epsilon$",
    lambda c: c["train_cfg"]["algorithm"]["clip_param"],
    lambda m: m["algorithm"]["clip_param"],
    lambda s: s["clip_coef"],
  ),
  (
    "Epochs per iteration",
    lambda c: c["train_cfg"]["algorithm"]["num_learning_epochs"],
    lambda m: m["algorithm"]["num_learning_epochs"],
    lambda s: s["update_epochs"],
  ),
  (
    "Minibatches per epoch",
    lambda c: c["train_cfg"]["algorithm"]["num_mini_batches"],
    lambda m: m["algorithm"]["num_mini_batches"],
    lambda s: s["num_minibatches"],
  ),
  (
    "Entropy coefficient",
    lambda c: c["train_cfg"]["algorithm"]["entropy_coef"],
    lambda m: m["algorithm"]["entropy_coef"],
    lambda s: s["ent_coef"],
  ),
  (
    "Value-loss coefficient",
    lambda c: c["train_cfg"]["algorithm"]["value_loss_coef"],
    lambda m: m["algorithm"]["value_loss_coef"],
    lambda s: s["vf_coef"],
  ),
  (
    "Clipped value loss",
    lambda c: c["train_cfg"]["algorithm"]["use_clipped_value_loss"],
    lambda m: m["algorithm"]["use_clipped_value_loss"],
    lambda s: s["clip_vloss"],
  ),
  (
    "Max. gradient norm",
    lambda c: c["train_cfg"]["algorithm"]["max_grad_norm"],
    lambda m: m["algorithm"]["max_grad_norm"],
    lambda s: s["max_grad_norm"],
  ),
  (
    "Desired / target KL",
    lambda c: c["train_cfg"]["algorithm"]["desired_kl"],
    lambda m: m["algorithm"]["desired_kl"],
    lambda s: s["target_kl"],
  ),
  (
    "Stop epochs at the KL",
    lambda c: c["train_cfg"]["algorithm"]["early_stop_kl"],
    lambda m: m["algorithm"].get("early_stop_kl"),
    lambda s: s["target_kl"] is not None,
  ),
  (
    "Advantage normalization per minibatch",
    lambda c: c["train_cfg"]["algorithm"]["normalize_advantage_per_mini_batch"],
    lambda m: m["algorithm"]["normalize_advantage_per_mini_batch"],
    lambda s: s["norm_adv"],
  ),
  ("Parallel environments", _envs, lambda m: None, lambda s: s["num_envs"]),
  (
    "Steps per environment and iteration",
    lambda c: c["train_cfg"]["num_steps_per_env"],
    lambda m: m["num_steps_per_env"],
    lambda s: s["num_steps"],
  ),
  (
    "Iterations",
    lambda c: c["train_cfg"]["max_iterations"],
    lambda m: m["max_iterations"],
    lambda s: s["num_iterations"],
  ),
  (
    "Actor",
    lambda c: _net(c["train_cfg"]["actor"]),
    lambda m: _net(m["actor"]),
    lambda s: r"$\times$".join(map(str, s["hidden"])) + f", {s['activation']}",
  ),
  (
    "Critic",
    lambda c: _net(c["train_cfg"]["critic"]),
    lambda m: _net(m["critic"]),
    lambda s: r"$\times$".join(map(str, s["hidden"])) + f", {s['activation']}",
  ),
  (
    "Initial action std",
    lambda c: c["train_cfg"]["actor"]["distribution_cfg"]["init_std"],
    lambda m: m["actor"]["distribution_cfg"]["init_std"],
    lambda s: round(s["init_std"], 2),
  ),
  (
    "Action clipping",
    lambda c: f"$\\pm${number(c['train_cfg']['clip_actions'])}",
    lambda m: "none" if m["clip_actions"] is None else m["clip_actions"],
    lambda s: s["clip_actions"],
  ),
  (
    "Action-std cap (log)",
    lambda c: c["train_cfg"]["actor"]["distribution_cfg"]["std_range"][1],
    lambda m: None,
    lambda s: None,
  ),
  (
    "Action-bound loss",
    lambda c: c["train_cfg"]["algorithm"]["bound_loss_coef"],
    lambda m: None,
    lambda s: None,
  ),
  (
    "Action-head init scale",
    lambda c: c["train_cfg"]["algorithm"]["action_head_init_scale"],
    lambda m: None,
    lambda s: None,
  ),
)


def _cell(v: Any) -> str:
  if v is None:
    return "--"
  if isinstance(v, bool):
    return "yes" if v else "no"
  if isinstance(v, str):
    return v
  return number(v)


def teacher_table() -> tuple[str, dict]:
  configs = {t: teacher_config(t) for t in TASKS}
  refs = {"mjlab": mjlab(), "maniskill": maniskill()}
  rows = [["Seeds", *[str(len(configs[t][1])) for t in TASKS], "--", "--"]]
  for label, ours, of_mjlab, of_maniskill in TEACHER_ROWS:
    reference = {
      "mjlab": of_mjlab(refs["mjlab"]),
      "maniskill": of_maniskill(refs["maniskill"]),
    }
    cells = []
    for task in TASKS:
      value = ours(configs[task][0])
      ref = reference[REFERENCE[task]]
      differs = ref is not None and _cell(value) != _cell(ref)
      cells.append(_cell(value) + (MARK if differs else ""))
    rows.append(
      [label, *cells, _cell(reference["mjlab"]), _cell(reference["maniskill"])]
    )
  caption = (
    "PPO settings of the state teachers, as the runs logged them (W\\&B config of "
    "every teacher seed: the finished runs of the state task whose configs equal the "
    "deployed teacher's up to the seed, in any W\\&B group). One column per task, then the two "
    "references: MJLab's lift-cube example (YAM arm) and ManiSkill3's PPO baseline "
    "with the command its examples use for Push-T (ppo.py at commit "
    f"{refs['maniskill']['sha'][:7]}). {MARK}: differs from the task's reference, "
    "MJLab for Cube Lifting, ManiSkill3 for the pushing tasks. Parallel environments: "
    "over all GPUs (environments per GPU times four GPUs). Steps per environment and "
    "iteration: the rollout length before each update. Actor and critic: hidden "
    "layers and activation. Action clipping: the bound on the policy output; the "
    "action-std cap, the action-bound loss and the action-head initialization keep "
    "the Gaussian policy inside it (rows without a reference value have none)."
  )
  header = ["Parameter", *[task_name(t) for t in TASKS], "MJLab", "ManiSkill3"]
  text = latex_table(
    "lccccc", header, rows, caption, "tab:hyper-teacher", rules=(1, 15, 18)
  )
  return text, {t: configs[t][2] for t in TASKS}


def student_table() -> str:
  per_task = {}
  for task in TASKS:
    runs = students(task)
    cfg = representative(task, "DinoV2ViTS14-AfaFull6")["config"]
    seeds = {}
    for r in runs:
      seeds.setdefault(r["variant"], set()).add(r["seed"])
    per_task[task] = (cfg, max(len(s) for s in seeds.values()), runs)
  rows = []

  def add(label: str, get: Any) -> None:
    rows.append([label, *[get(task, *per_task[task]) for task in TASKS]])

  def alg(key: str) -> Any:
    return lambda t, c, s, r: number(c["train_cfg"]["algorithm"][key])

  add("Seeds per variant", lambda t, c, s, r: str(s))
  add("Epochs per iteration", alg("num_learning_epochs"))
  add("Gradient length (steps)", alg("gradient_length"))
  add("Learning rate", alg("learning_rate"))
  add("Max. gradient norm", alg("max_grad_norm"))
  add("Loss", lambda t, c, s, r: c["train_cfg"]["algorithm"]["loss_type"].upper())
  add("Parallel environments", lambda t, c, s, r: number(_envs(c)))
  add(
    "Steps per environment and iteration",
    lambda t, c, s, r: number(c["train_cfg"]["num_steps_per_env"]),
  )
  add(
    "Minibatch (transitions per GPU)",
    lambda t, c, s, r: number(c["env_cfg"]["scene"]["num_envs"]),
  )
  add(
    "Batch per gradient step (per GPU)",
    lambda t, c, s, r: number(
      c["env_cfg"]["scene"]["num_envs"] * c["train_cfg"]["algorithm"]["gradient_length"]
    ),
  )
  add(
    "Gradient steps per iteration",
    lambda t, c, s, r: number(
      c["train_cfg"]["algorithm"]["num_learning_epochs"]
      * (
        c["train_cfg"]["num_steps_per_env"]
        // c["train_cfg"]["algorithm"]["gradient_length"]
      )
    ),
  )
  add("Iterations", lambda t, c, s, r: number(c["train_cfg"]["max_iterations"]))
  add("Policy head", lambda t, c, s, r: _net(c["train_cfg"]["student"]))
  add(
    "Action std (exploration, fixed)",
    lambda t, c, s, r: number(
      c["train_cfg"]["student"]["distribution_cfg"]["init_std"]
    ),
  )
  check = {
    task: sorted(
      {
        json.dumps(run(r["run"])["config"]["train_cfg"]["algorithm"], sort_keys=True)
        for r in per_task[task][2]
      }
    )
    for task in TASKS
  }
  afa = []
  for variant in VARIANTS:
    if "Afa" not in variant:
      continue
    found = [
      (t, representative(t, variant))
      for t in TASKS
      if any(r["variant"] == variant for r in students(t))
    ]
    vision = found[0][1]["config"]["train_cfg"]["student"]["cnn_cfg"]["vision"]
    afa.append((variant, vision, [t for t, _ in found]))
  caption = (
    "DAgger distillation settings of the visual students (RSL-RL Distillation), from "
    "the W\\&B configs of the runs; every seed and variant of a task uses the same "
    "settings. The student acts, the state teacher labels every step, and the loss "
    "is the mean-squared error between the student's and the teacher's mean action. "
    "A minibatch is one stored step of all environments on a GPU; the loss of "
    "gradient-length consecutive steps is summed before one optimizer step (Adam). "
    "Batch per gradient step: environments per GPU times the gradient length. "
    "Gradient steps per iteration: epochs times steps per iteration divided by the "
    "gradient length. Policy head: hidden layers and activation of the MLP on the "
    "visual features and the proprioception. Action std: the Gaussian's standard "
    "deviation, fixed, the exploration noise of DAgger."
  )
  header = ["Parameter", *[task_name(t) for t in TASKS]]
  text = latex_table(
    "lccc", header, rows, caption, "tab:hyper-student", rules=(1, 6, 12)
  )
  afa_rows = [
    [
      variant_name(v),
      cfg["encoder"].replace("_", r"\_"),
      str(cfg["afa_num_heads"]),
      str(cfg["projected_channels"]),
      ", ".join(task_name(t) for t in tasks),
    ]
    for v, cfg, tasks in afa
  ]
  afa_caption = (
    "AFA settings per encoder, from the students' vision config: AFA heads (the "
    "encoder's channels divided by 64, one 64-dimensional head per slice) and the "
    "per-head projection the config carries (unused at full width); the layer each "
    "encoder's AFA reads is listed in the architecture tables."
  )
  text += "\n" + latex_table(
    "llrrl",
    ["Variant", "Encoder", "Heads", "Projected channels", "Tasks"],
    afa_rows,
    afa_caption,
    "tab:hyper-afa",
  )
  for task, configs in check.items():
    if len(configs) != 1:
      text += (
        f"% {task}: {len(configs)} different algorithm configs among the students\n"
      )
  return text


def analysis_table() -> str:
  from vbrl.analysis import probes
  from vbrl.analysis.feature_analysis import STATE_PAIR_SEED
  from vbrl.analysis.stats import LEVEL, RESAMPLES

  alphas = ", ".join(rf"$10^{{{int(round(math.log10(a)))}}}$" for a in probes.ALPHAS)
  rows = [
    ["Linear probe", "Model", "ridge regression on standardized features and targets"],
    ["", r"$\alpha$ grid", alphas],
    [
      "",
      "Selection",
      f"{probes.FOLDS}-fold cross-validation, folds grouped by episode",
    ],
    [
      "",
      "Split",
      f"{100 * (1 - probes.TEST_FRACTION):.0f} / {100 * probes.TEST_FRACTION:.0f} \\% by episode (seed {probes.SPLIT_SEED})",
    ],
    ["", "Angles", r"as $\sin$ and $\cos$"],
    ["MLP probe", "Architecture", f"one hidden layer of {probes.HIDDEN} ReLU units"],
    [
      "",
      "Optimizer",
      f"Adam, learning rate {number(probes.LEARNING_RATE)}, batch {probes.BATCH}",
    ],
    [
      "",
      "Early stopping",
      f"patience {probes.PATIENCE} epochs on {100 * probes.VALIDATION_FRACTION:.0f} \\% held-out training episodes, at most {probes.MAX_EPOCHS} epochs, best weights",
    ],
    [
      "kNN probe",
      "Neighbors",
      ", ".join(map(str, probes.NEIGHBORS))
      + ", distance-weighted, chosen as $\\alpha$",
    ],
    [
      "Bootstrap",
      "Resamples",
      f"{RESAMPLES:,}".replace(",", "{,}")
      + f", percentile {100 * LEVEL:.0f} \\% interval",
    ],
    ["", "Unit", "whole trials (real, twins), whole episodes (held-out states)"],
  ]
  rows += hirescam_rows()
  rows += [
    [
      "Feature distance",
      "Distance",
      r"cosine distance $1 - \cos(f_a, f_b)$ of the features the policy head receives",
    ],
    [
      "",
      r"$D_\mathrm{state}$ pairs",
      f"one random twin from another trial per pair (seed {STATE_PAIR_SEED}), as many pairs as twins",
    ],
  ]
  caption = (
    "Settings of the feature analysis, read from the code (probes.py, stats.py, "
    "gradcam.py, feature_analysis.py). HiResCAM: the layer whose activations and "
    "gradients form the map, per variant; the map sums the absolute "
    "gradient-times-activation over channels per action dimension, averages over "
    "the action dimensions and is upsampled bilinearly to the image; it is "
    "binarized by keeping as many top pixels as the gripper, object and goal mask "
    "has."
  )
  return latex_table(
    "llp{9cm}",
    ["Measure", "Setting", "Value"],
    rows,
    caption,
    "tab:hyper-analysis",
    rules=(5, 8, 9, 11, len(rows) - 2),
  )


def hirescam_rows() -> list[list[str]]:
  from vbrl.analysis.gradcam import grid_layer
  from vbrl.vision.architectures import ARCHITECTURES
  from vbrl.vision.registry import build_encoder

  rows = []
  for k, variant in enumerate(VARIANTS):
    config = ARCHITECTURES[variant]
    encoder = build_encoder(config, input_dim=(224, 224))
    target = grid_layer(encoder, config)
    name = next(n for n, m in encoder.named_modules() if m is target) or "backbone"
    rows.append(
      [
        "HiResCAM" if k == 0 else "",
        variant_name(variant),
        r"\texttt{" + name.replace("_", r"\_") + "}",
      ]
    )
  return rows


def build() -> list:
  teacher, differ = teacher_table()
  written = [write("table_hyper_teacher", teacher)]
  written.append(write("table_hyper_student", student_table()))
  written.append(write("table_hyper_analysis", analysis_table()))
  for task, items in differ.items():
    if items:
      print(f"{task}: teacher seeds differ: {items}")
  from vbrl.analysis.appendix.common import OUT
  from vbrl.analysis.behavior import write_csv

  written.append(write_csv(OUT / "config_vs_runs.csv", differences()))
  return written


__all__ = ["build", "maniskill", "mjlab"]


SKIPPED = (
  "seed",
  "run_name",
  "multi_gpu",
  "resume",
  "wandb_tags",
  "logger",
  "experiment_name",
  "load_run",
  "upload_model",
  "evaluation_scenes",
)


def _flat(d: Any, prefix: str = "") -> dict:
  if isinstance(d, dict):
    out = {}
    for k, v in d.items():
      out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
    return out
  if isinstance(d, list | tuple):
    return {
      prefix: [_flat(v)[""] if not isinstance(v, dict | list | tuple) else v for v in d]
    }
  return {prefix: d}


def _same(a: Any, b: Any) -> bool:
  if isinstance(a, list) and isinstance(b, list):
    return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
  try:
    return a == b or float(a) == float(b)
  except (TypeError, ValueError):
    return False


def differences() -> list[dict]:
  # The code's runner and env configs (registry) against what each final run logged.
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

  import vbrl.tasks  # noqa: F401
  from vbrl.analysis.dataset import task_id
  from vbrl.analysis.plot_style import TASKS as STYLE

  def norm(x: Any) -> Any:
    return json.loads(json.dumps(x, default=lambda v: getattr(v, "__dict__", str(v))))

  out = []
  for task in TASKS:
    ids = {"Teacher": (TEACHERS[task], f"Mjlab-{STYLE[task].wandb}-State-Trossen")}
    for r in students(task):
      ids.setdefault(r["variant"], (r["run"], task_id(task, r["variant"])))
    for name, (rid, tid) in ids.items():
      logged = run(rid)["config"]
      pairs = (
        ("train_cfg", dataclasses.asdict(load_rl_cfg(tid)), logged["train_cfg"]),
        (
          "env_cfg.scene.num_envs",
          {"": load_env_cfg(tid).scene.num_envs},
          {"": logged["env_cfg"]["scene"]["num_envs"]},
        ),
      )
      for where, code, used in pairs:
        code, used = _flat(norm(code)), _flat(norm(used))
        for key in code:
          if key in used and not any(s in key for s in SKIPPED):
            if not _same(code[key], used[key]):
              out.append(
                {
                  "task": task,
                  "policy": name,
                  "run": rid,
                  "setting": f"{where}.{key}".rstrip("."),
                  "code": code[key],
                  "run_used": used[key],
                }
              )
  return out
