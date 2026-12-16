# Appendix tables and figures

Every value comes from the code, the configs the runs logged, or the result files; none
is typed in. Each `.tex` starts with a caption draft (`% Caption draft:`) and a label.

```bash
uv run python -m vbrl.analysis.appendix                # every part
uv run python -m vbrl.analysis.appendix --part hyper   # one part
```

**Sources.**
- **Runs:** the final runs' W&B configs and summaries, cached once per run in
  `artifacts/appendix/wandb/<run>.json`:
  - every teacher seed (the deployed teacher's group);
  - every student seed of `behavior/training_time_<task>.csv`;
  - the end-to-end runs.
- **References:** MJLab's lift-cube example (`yam_lift_cube_ppo_runner_cfg`, from the
  installed `mjlab`) and ManiSkill3's PPO baseline. The baseline's `ppo.py` and
  `examples.sh` were fetched at commit `62ff3a5`
  (`artifacts/appendix/references/`); the Push-T command of `examples.sh` overrides the
  defaults.

## Outputs

| Output | Content | Sources | Part |
|---|---|---|---|
| `table_hyper_teacher.tex` | teacher PPO settings per task, MJLab and ManiSkill3 columns; `*` marks a value that differs from the task's reference (MJLab for Cube Lifting, ManiSkill3 for the pushing tasks) | W&B `train_cfg`/`env_cfg` of every teacher seed (found by config, all agree), `mjlab`, ManiSkill3 `ppo.py` + `examples.sh` | `appendix/hyper.py` |
| `table_hyper_student.tex` | DAgger settings per task (batch sizes from RSL-RL's `Distillation.update`: one stored step per minibatch, a gradient step every `gradient_length` steps), and the AFA settings per encoder | W&B configs of the students | `hyper.py` |
| `table_hyper_analysis.tex` | probe, bootstrap, HiResCAM and feature-distance settings; the HiResCAM layer per variant from `gradcam.grid_layer` on the built encoders | `probes.py`, `stats.py`, `gradcam.py`, `feature_analysis.py` | `hyper.py` |
| `config_vs_runs.csv` | every setting where the current code's runner or env config differs from what a final run used | `mjlab` registry against W&B | `hyper.py` |
| `table_observations.tex` | observation terms and dimensions: teacher actor, critic, student, per task; noise; and the action space | built student environments (dimensions, cached in `artifacts/appendix/observation_dims.json`), W&B configs (noise, actions) | `observations.py` |
| `table_randomization.tex` | every randomized factor with its range, distribution, per episode or per environment, and whether the teacher has it | W&B `env_cfg.events`, commands, robot actuators; the wood bank from `scenes.presets` | `randomization.py` |
| `table_arch_cnn.tex`, `table_arch_vit.tex`, `table_arch_afa.tex` | layers, output shapes and parameters, traced with forward hooks on the built encoders (224 × 224 input); the AFA table for its three encoders | `vision.registry.build_encoder`, `vision.architectures` | `architectures.py` |
| `table_preprocessing.tex` | preprocessing per encoder and the input shape the backbone receives | `vision.registry` preprocessing functions | `architectures.py` |
| `e2e_runs.csv` | the end-to-end PPO baselines that exist: final success and overlap, runtime | W&B | `e2e.py` |
| `table_dinov3.{tex,csv}`, `fig_dinov3.{pdf,csv}` | DINOv3 + AFA against DINOv2 + AFA: sim success and overlap, real successes and overlap, linear probe error on twins and real frames; learning curves | `behavior/sim_<task>.csv`, `real_trials_<task>.csv`, `learning_curves_<task>.csv`, `probe_summary_<task>.csv` (Table 5.1's files) | `dinov3.py` |
| `fig_real_layout.{pdf,csv}` | top-down layout of the real starts (one per template position), the three goals and the training ranges | `control.configurations` (measured starts and goals, cached in `artifacts/appendix/layout_<task>.json`), W&B commands | `layout.py` |

## Findings and limits

- **Code against runs** (`config_vs_runs.csv`). The tables use what the runs used.
  Only two settings differ, both overridden on the command line:
  - The teachers ran 8,192 environments per GPU (the code's default is 1,024).
  - Chain Pushing's teacher ran 20,000 iterations and its students 15,000; the code
    says 8,000.
- **Teacher seeds:** three per task. A seed is a finished run of the task's state task
  whose `train_cfg` and `env_cfg` equal the deployed teacher's up to the seed, the run
  naming, object addresses, refactored module paths and empty fields
  (`common.teacher_seeds`).
  - Push-T's other two seeds sit in another W&B group than the deployed `auxcyfuo`
    (`overT-merged_…`): `y19k4ry4` and `6lsan1db` in `teacher-seeds_PushT-State-Trossen`.
  - Their settings equal `auxcyfuo`'s; the only raw difference, `absolute_names`
    missing against `[]`, means the same.
  - Chain Pushing's earlier `chain3-teacher` group is not counted: its config differs.
- **Table 4.4** (parameter counts) could not be checked: the thesis is not in the repo
  or on this machine. The traced counts:

  | Encoder | Parameters | Of which adapter |
  |---|---|---|
  | Scratch CNN | 9,513,376 | 9,437,440 (the flatten head) |
  | Scratch ViT | 553,856 | |
  | DINOv2 + AFA | 22,502,272 | 445,696 |
  | R3M + AFA | 36,107,584 | 12,599,552 |
  | R3M L3 + AFA | 26,662,208 | 3,154,176 |

  The tables have the per-layer counts.
- **AFA's LayerNorm:** the attention pool's own LayerNorm (`pool.norm`) is built but
  never called in its forward pass. The AFA table lists it and counts its parameters.
- **End-to-end baseline (Part 5): incomplete.** Cube Lifting and Push-T each have three
  finished seeds:
  - Cube Lifting: 3,500 iterations, 3.3–3.4 h on four GPUs.
  - Push-T: 14,000 iterations, 9.2–9.3 h.
  - No Chain Pushing run exists, although the task is registered
    (`Mjlab-PushChain3-WoodTableImageGoalE2E-…`).
  - All six reach 0 % success. The three Push-T seeds end at the same overlap (5.5 % in
    the training distribution, 4.6 % on `wood049`), as a policy that never moves the T
    would.
  - The table and figure are not made; `e2e_runs.csv` holds what exists.
- **Training on the photo of the real table (Part 6): no data.** The Push-T `RealTable`
  task IDs were removed in `9da0268`. W&B holds no run of them (93 runs in the project;
  none with `RealTable` in name, group, tags or config), and no real trials of such a
  policy are in the repo. `abac611` mentions five real runs of `rzf11em2`, a run that
  no longer exists in W&B.
- **DINOv3:**
  - DINOv2 + AFA's numbers equal Table 5.1's exactly (checked against
    `behavior/table_main.csv`).
  - In simulation the two are on par. Push-T: success 75.0 ± 2.5 % against
    70.8 ± 6.9 %, final overlap 91.6 against 91.3 %. Chain Pushing: 19.3 against
    21.1 %, overlap 78.5 against 78.9 %.
  - On the robot DINOv3 + AFA is not better. Push-T: 1 against 7 of 15 successes,
    final overlap 64 against 78 %, probe error on real frames 57 against 38 mm. Chain
    Pushing: 0 against 0 of 15, at a final overlap of about 23 % for both.
- **Real layout:** the real cube starts lie well outside Cube Lifting's training start
  range (x 0.30–0.35 m, y ±0.10 m). In the pushing tasks some real starts reach
  beyond the training start range.
