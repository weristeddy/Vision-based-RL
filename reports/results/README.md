# Results chapter: figures, tables and their data

Cube Lifting (`lift_cube`), Push-T (`push_t`) and Chain Pushing (`push_chain`),
behavior and feature analysis alike. The prediction analysis follows in round 2.

Code: `src/vbrl/analysis/` on top of commit `672abee` (uncommitted when this was
written, 2026-12-02). Every compute script skips work that exists unless given
`--force`; every plot or table script reads only the CSVs (and, for HiResCAM, the
saved maps) and runs in seconds.

```bash
# behavior data (W&B, re-evaluations in artifacts/evaluation/, real-robot results)
uv run python -m vbrl.analysis.behavior --task lift_cube --task push_t [--force]
# feature dataset, measures and their summaries, per task
uv run python -m vbrl.analysis.dataset --task push_t          # -> artifacts/analysis/push_t/
uv run python -m vbrl.analysis.feature_analysis --task push_t
uv run python -m vbrl.analysis.feature_summary --task push_t
# why features shift on real images: blur test and background swap (all tasks)
uv run python -m vbrl.analysis.mechanism [--task push_t] [--force]
uv run python -m vbrl.analysis.foreground_split [--task push_t] [--force] [--sheet-only]
uv run python -m vbrl.analysis.alignment [--task push_t] [--force]    # before appearance
uv run python -m vbrl.analysis.appearance [--task push_t] [--force]
uv run python -m vbrl.analysis.saliency_parts [--task push_t] [--force]
uv run python -m vbrl.analysis.jaccard_layers [--task push_t] [--force]   # GPU
# every figure and table from the CSVs
uv run python -m vbrl.analysis.plots.all
```

## Conventions

- Variants in order: Scratch CNN (`NatureCnn-FlattenRelu`), Scratch ViT
  (`CompactVit-Svea`), R3M (`R3MResNet50-Global`), R3M + AFA, R3M L3 + AFA (Push-T),
  DINOv2 (`DinoV2ViTS14-Global`), DINOv2 + AFA. DINOv3 + AFA (Push-T) only in
  appendix outputs. Names, colors, markers, sizes: `analysis/plot_style.py`.
- Outcome: Cube Lifting = success (`held_at_goal`: held and within 5 cm of the goal
  at the last step); Push-T = final overlap. `table_main` lists success for both
  (Push-T `final_success`, overlap ≥ 0.90 at the last step) plus the median real
  overlap or distance.
- Simulation: one value per seed and scene (512 episodes, seed 0, final checkpoint);
  mean ± standard deviation over the three seeds. Training distribution =
  `real_texture_wood` (W&B `eval/*` at the last iteration); reference = `wood049`.
- Deployed seed = `ckpts/deployment/<task>/policies.json`, the seed run on the robot.
- CIs: bootstrap 95 % percentile intervals, 1,000 resamples, over episodes for
  simulated states and over trials for real frames; every raw CSV keeps the ids.

## Data sources and corrections

- `artifacts/evaluation/<run>/final_evaluation.csv`: `vbrl-evaluate --scenes
  real_texture_wood`, run 2026-12-02 for the 18 Lift-Cube students and both teachers:
  W&B `eval/*` has no `held_at_goal` for Lift-Cube and the Push-T teacher no
  `final_success`.
- `artifacts/evaluation/<run>/object_color_sweep/`: Lift-Cube object color sweep,
  re-evaluated 2026-12-02. The W&B values are invalid and dropped: `colour_sweep`
  wrote `mat_rgba` only, and the cube is colored by `geom_rgba`, so the sweep showed
  the training colors (fixed in `scenes/builder.py`, `colour_sweep_geoms`).
- Learning curves: Lift-Cube logs no `held_at_goal` during training and the
  intermediate checkpoints are deleted; the curve is `at_goal` (cube within 5 cm at
  the last step), equal to `held_at_goal` at `wood049` in 17 of 18 final runs.

- Real Lift-Cube start positions: two starts were re-recorded on 2026-12-07 for
  every variant (goal 1 run 1, x 0.405 → 0.358, y −0.172 → −0.103; goal 2 run 2,
  x 0.43 → 0.237, y 0.12 → 0.142). The 15 cube positions (fitted on the start
  images, refined on the wrist frames) span x 0.235–0.401 m, y −0.152–0.143 m; none
  lies fully inside the students' training spawn range (x 0.30–0.35 m, y ±0.10 m;
  MJLab's default, kept): they lie 3 mm to 6.5 cm outside it (median 3.8 cm). The
  real Lift-Cube results therefore also test generalization to nearby cube
  positions.

- Chain Pushing: simulation results from W&B (groups
  `distill-yxkvn60y-imagegoal[-dinov3-256]`, teacher `yxkvn60y`; success
  `chain_final_success`, outcome `chain_overlap`); real evaluation 120 trials
  (8 variants × 3 goals × 5 runs, 30 s each, 2026-12-07; the two 2026-11 pilot trials
  are not part of it).

- Final distance to the goal (`table_main`, sim mean ± std and real median): Cube
  Lifting gripper center to the goal (`tcp_goal_error`); Push-T the T's position to
  the goal position (`position_error`; real: from the fitted end pose and
  `goal.json`); Chain Pushing the mean distance of the chain's ends and hinges to the
  goal's, in the better of the two end-to-end orderings (`analysis/chain.py`; sim:
  `analysis.chain_keypoints` re-evaluates every student and the teacher, 512
  episodes, seed 0, play config, into `artifacts/evaluation/<run>/chain_keypoints.csv`
  with one row per episode; real: from the fitted end pose and `goal.json`).

## Files

### behavior/

| file | thesis item |
| --- | --- |
| `learning_curves_<task>.csv` | data: `eval/*` history per run, teacher rows |
| `sim_<task>.csv` | data A, B, D: one row per run, scene, metric; `source` wandb or reevaluation |
| `color_sweeps_<task>.csv` | data E: one row per run and color (256 colors, 2 episodes each) |
| `real_trials_<task>.csv` | data C: one row per real trial |
| `lift_cube_real_successes.csv` | every Lift-Cube trial counted as a real success, for checking by hand |
| `fig_learning_curves.{pdf,csv}` | Fig. 5.1, learning curves per task |
| `fig_sim_vs_real.{pdf,csv}` | sim success (mean ± std over seeds) next to real success per variant and task, real counts written on the bars |
| `table_main.{tex,csv}` | Table 5.1; Spearman ρ of sim vs. real per task over the variants (sim mean over seeds, real mean over trials, 1,000 bootstrap resamples of variants): Cube Lifting on success, the push tasks on final overlap (Chain Pushing has no real success), every task also on final distance |
| `fig_heldout_change.{pdf,csv}` | reference (wood049) and held-out scenes: mean success (Cube Lifting) or final overlap over the three seeds, heatmap 0–100 % |
| `fig_heldout_absolute_<task>.{pdf,csv}` | appendix, absolute values ± std |
| `fig_color_grid_<task>_<object\|goal>.{pdf,csv}` | per-color grids; Push-T object in the main text |

### features/

| file | thesis item |
| --- | --- |
| `fig_features.{pdf,csv}` | the feature analysis in one figure: per task (columns) the linear probe's position error in cm (twin open, real filled, mean baseline dashed; own axis per task), r_real as bars (dashed at 1), and the HiResCAM Jaccard (twin, real; 0–1); bootstrap 95 % CIs over trials |
| `fig_features_probe_distance.{pdf,csv}` | the same without the Jaccard row (probe error and r_real), 10 cm high |
| `table_features_appendix.{tex,csv}` | every variant (DINOv3 + AFA included): probe error per component (position, yaw, hinges) on twins and real frames, Jaccard on twins and real frames, r_real, D_real, D_state, each with its CI |
| `fig_feature_overview.{pdf,csv}` | overview across tasks: linear probe error (twin open, real filled) in % of the mean baseline, and r_real as bars, per variant; bootstrap 95 % CIs over trials as error bars |
| `fig_feature_overview_probe.{pdf,csv}` | the probe row alone |
| `fig_feature_overview_distance.{pdf,csv}` | the r_real row alone |
| `table_pairs.{tex,csv}` | real-frame selection per task (one column per task, Chain Pushing filled in round 2): candidates, rejections by reason, kept pairs, kept pairs per variant |
| `pairs_summary_<task>.csv` | real-frame selection per variant and goal |
| `pairs_<task>.csv` | every real frame considered: trial, step, object/goal IoU with its twin, kept, reason |
| `probes/probe_per_image_<task>.csv.gz` | one row per pair image (twin, real): true and predicted state, error per component, trial, step; not in git (26–37 MB), rebuilt by `analysis.feature_analysis` |
| `probes/probe_summary_<task>.csv` | per target and set (held-out sim, twin, real, mean baseline): mean, CI, median; real / twin ratio |
| `probes/probe_shift_<task>.csv` | why twins are harder than held-out episodes: held-out states rendered in `wood049` (scene only) and the pairs' states rendered in the training woods (states only); the states account for the whole gap |
| `probes/fig_probes.{pdf,csv}` | probe error per variant on held-out sim episodes, twins and real frames, with the mean baseline |
| `probes/table_probe_components.{tex,csv}` | linear probe error per pose component (x, y, z or yaw, hinges, position, keypoints), held-out / twin / real, with the mean baseline |
| `distance/distance_pairs_<task>.csv.gz` | one row per pair: twin vs twin of another trial (D_state), real vs twin (D_real) |
| `distance/distance_summary_<task>.csv` | D_state, D_real, r_real with CIs |
| `distance/camera_gap_<task>.csv` | the pairs' twins rendered twice with one fixed appearance (no light, color or texture draws), once with the policy's training camera on the flat table and once with the rig geometry: D_camera between the two (`relative_to_D_state`, comparable to r_real), probe error on both, mean pixel difference |
| `distance/fig_causes.{pdf,csv}` | r_real against probe error real / twin, real outcome written at each point |
| `hirescam/jaccard_per_image_<task>.csv.gz` | one row per image of a pair |
| `hirescam/jaccard_summary_<task>.csv` | means with CIs |
| `hirescam/table_jaccard.{tex,csv}` | Jaccard on twins and on real images |
| `hirescam/saliency_parts_<task>.csv` | where the maps fall, per variant, image and part (gripper, object, goal, outside the mask): share of the map's mass, share of the top pixels, share of the part's pixels among the top pixels, the part's share of the image; CIs over trials |
| `hirescam/table_saliency_parts.{tex,csv}` | mass share and salient share of gripper, object and goal, twin → real |
| `hirescam/table_lift_parts.{tex,csv}` | Cube Lifting: Jaccard and share of the top pixels on gripper, cube and outside the mask, twin → real (the Jaccard's rise comes from the gripper; the mask is the twin's for both images) |
| `hirescam/jaccard_layers_<task>.csv`, `table_jaccard_layers.{tex,csv}` | Jaccard of the Scratch CNN at conv1 and conv3 and of the Scratch ViT at its patch embedding, the last block's attention input and its output (all-zero maps: the CLS readout gives the last patch tokens no gradient), all pairs, CIs over trials |
| `hirescam/fig_saliency_all_<task>.{pdf,csv}` | appendix, every variant on the same pairs (arm near the object) |
| `hirescam/fig_jaccard.{pdf,csv}` | Jaccard index per task and main variant, twin (open) and real (filled) joined by a line, bootstrap 95 % CIs over trials |
| `hirescam/fig_saliency.{pdf,csv}` | Scratch ViT on one real frame per task: HiResCAM map and its top pixels vs. the mask (Jaccard in the corner). Frames chosen by eye among those where object, goal and gripper are fully visible and apart, ranked by Jaccard + map mass inside the mask (+ half the goal's salient share); chosen example, not typical. The CSV lists the frames, their Jaccard, the task mean, the map mass inside the mask and the salient share of the goal |
| `table_features.{tex,csv}` | appendix: probe error sim/real per component, r_real |
| `mechanism/blur_<task>.csv` | blur test: D_real, D_state, r_real per variant and blur σ (`condition` both, real_only, twin_only), CIs |
| `mechanism/fig_blur.{pdf,csv}` | D_real (log) and r_real against σ, both images blurred, main variants |
| `mechanism/background_<task>.csv` | background swap: D_state, D_real, D_foreground, D_background (composite A), the reverse composite B, each also / D_state and the two shares / D_real, CIs; dilation and foreground fraction |
| `mechanism/fig_background.{pdf,csv}` | foreground and background shares of D_real per variant, their sum as a line |
| `mechanism/composites_<task>.png` | 6 random pairs: real, twin, real with the mask outline, composite A, composite B |
| `mechanism/split_<task>.csv` | foreground split: D_part, D_part / D_real, D_part / D_state for the real arm, cables, arm with cables, object and goal, and all three, each alone on the twin; CIs, image fraction of each mask |
| `mechanism/fig_foreground_split.{pdf,csv}` | D / D_state of arm, cables, object and goal (each alone on the twin) and the background (composite A), with r_real as a line; `fig_foreground_split_shares` the same as shares of D_real |
| `mechanism/fig_background.{pdf,csv}` | D_foreground / D_state and D_background / D_state with r_real as a line; `fig_background_shares` as shares of D_real |
| `mechanism/offsets_<task>.csv` | measured real misalignment and appearance gap per part (object, arm): centroid and best-shift offset in px, best-shift offset in mm (twin px per mm from the offset renders), IoU before and after the best shift, brightness and saturation real − twin, for the object also real / twin and hue; median, p10, p90 |
| `mechanism/offsets_pairs_<task>.csv.gz` | the same per pair |
| `mechanism/misalignment_<task>.csv` | D and D / D_state of the fixed-appearance twin against itself with the object or the gripper moved (mm), of the twin against itself shifted (px), of the real image, and of the real arm or object pasted onto the twin unaligned and aligned by its measured best shift (pairs whose aligned IoU ≥ 0.6, and all pairs unaligned); CIs |
| `mechanism/fig_misalignment.{pdf,csv}` | D / D_state against object offset, gripper offset, image shift (log); shaded the measured real offsets p10–p90 with the median as a line (image shift: the arm's offset in px); each variant's r_real as a tick on the right |
| `mechanism/appearance_<task>.csv` | D and D / D_state of the twin against itself with the arm's or object's brightness, hue, saturation or gamma changed, or moved to the real part's measured mean color; the real image as reference; CIs |
| `mechanism/fig_appearance.{pdf,csv}` | D / D_state per change and variant (log), the aligned real arm and object as the last group of each part, r_real ticks on the right |
| `mechanism/split_composites_<task>.png` | 6 random pairs: real, twin, masks painted on the real frame (arm magenta, cables cyan, object and goal yellow), then the composites arm, cables, arm with cables, object and goal |

### prediction/

| file | thesis item |
| --- | --- |
| `predictors.csv` | one row per task and variant: every predictor and the real outcome (deployed seed for every feature measure): sim outcome per scene as mean over the three seeds and as the deployed seed's value (`*_deployed`); linear probe position error on sim_test, sim_twin and real, and real / twin; D_real, D_state, r_real; Jaccard on twins and real |
| `table_rho.{csv,tex}` | Spearman ρ of every measure in `predictors.csv` with the real outcome (Cube Lifting: mean final distance; pushing: mean final overlap), main variants, per task and pooled over the within-task ranks. Measure and outcome are oriented (`better` column) so that a positive ρ ranks the variants like the real outcome; D_state is oriented as higher is better. Bootstrap 95 % CI over variants (pooled: resampled within each task, ranked again), 1,000 resamples; `*_resamples_kept` counts resamples with no constant column |
| `fig_prediction.{pdf,csv}` | round 2: `uv run python -m vbrl.analysis.plots.fig_prediction` |

## Large data (not in git)

`artifacts/analysis/<task>/`: `manifest.json` (states, pairs, split seed, deployed
seeds, real-frame source), `dataset/` (states, rendered train/test, real frames and
their twins), `features/<variant>.npz`, `hirescam/<variant>.npz` (maps per pair) and
`hirescam/pairs.npz` (both images and the mask of every pair).

## Feature analysis: data and method

Each measure is computed for the deployed seed of every variant (the seed run on the
robot, `ckpts/deployment/<task>/policies.json`). All variants see the same images.

### Sampling rule (every task, simulation and robot)

One rule: every 5th control step (0.25 s at 20 Hz), for as long as the object's true
state is known.

- Push-T: the whole episode or trial, 20 s (the robot ran Push-T for 20 s, so the
  probe's rollouts do too, instead of the 10 s training episode). The T's pose is
  fitted on every frame from the policy's own camera, so the moving T is known
  throughout; the pushing phase, with the T moving and rotating, is the part of the
  task the policy has to perceive.
- Chain Pushing: as Push-T, over the whole 30 s trial (training episodes are 15 s);
  the chain's pose (center x, y, center link yaw, two hinges) fitted on every frame
  of the external camera, the policy's own.
- Cube Lifting: until the gripper center comes within 3 cm of the cube (in
  simulation the cube's position, on the robot its measured start position). The
  cube is measured once, on the start image; that pose holds only until the gripper
  touches it, after which the cube moves with the gripper and nothing measures it.
  The cut is this measurement limit; the cube is never held in any frame.

The Cube Lifting approach lasts only about 1–1.3 s, so it yields about 5 frames per
episode or trial against Push-T's 80. The probe training data is the same size for
both tasks; the real test pool is smaller for Cube Lifting.

Consequence for r_real: it is normalized by the task's own state variety (D_state),
which differs between the tasks (a static external camera over a 20 s push against a
wrist camera over a 1 s approach). r_real ranks variants within a task; across tasks,
compare D_real itself.

### 1. Simulated probe data (rollouts)

- Policies: the deployed seed of every main-variant student of the task (Push-T and
  Chain Pushing 7 incl. R3M L3 + AFA, Cube Lifting 6; DINOv3 + AFA, appendix only, is measured on
  the same data but contributes no rollouts), play config in the training distribution
  (`real_texture_wood`), seed 0, the sampling rule above.
- Candidates: the sampling rule on 4× as many states as kept, so the kept states
  spread over many episodes. Candidates with the object out of view (fewer than 20
  object pixels in the rendered image) are dropped, as for the real frames: failing
  rollouts that never reach the cube otherwise filled a third of the Cube Lifting
  data with frames the probe cannot read.
- 5,000 states per task, the same number per student, drawn at random (seeded)
  from that student's in-view candidates.
- Object spawn range: the x, y range of the objects in the real pairs, plus 1 cm,
  instead of the students' training range (Push-T x 0.2–0.5, y ±0.2; Cube Lifting
  x 0.30–0.35, y ±0.10): with the training range the pairs' states lay outside the
  probe's data (Cube Lifting: 74 % of the pairs in x), and the twins' probe error was
  twice the held-out error while rendering held-out states in `wood049` changed
  nothing. Episode length: the real trials' (Push-T 20 s, trained on 10 s; Chain
  Pushing 30 s, trained on 15 s). Everything else as in the play config.
- Push tasks: each episode also starts like a real trial (`pairs.START_MARGIN_RAD`,
  since 2026-12-10): the object's yaw, and the chain's hinges, within ±10° of a
  randomly drawn real start (hinges clipped to the simulator's ±95°), and the goal
  one of the task's three real goals. The real starts repeat a few setups, and the
  real chains are folded near the joint limit far more often than the task's own
  uniform draws: with those, 73 % of the chain twins had a close training state and
  the probes read no hinge on the twins (all near the mean baseline); now 93 %, and
  the scratch encoders read them (Scratch ViT 44/41° on the twins, baseline 58°).
- Rendered once with the rig geometry (below) and the training distribution's
  random appearance.
- Split by episode, 80 % / 20 % (seed 0): the probe is fitted on the 80 %; the 20 %
  is the held-out simulated test set.

### 2. Real frames and their simulated twins

Candidate frames: the sampling rule above on every trial of every variant, from the
policy's own camera (Push-T and Chain Pushing external, Cube Lifting wrist).

Real state per frame:
- Push-T and Chain Pushing: the object's pose from the rig fit
  (`rig.measure.measure_object`, unchanged; run in 12 parallel processes) on that
  frame; the goal from the trial's `goal.json`.
- Lift-Cube: the cube's pose from the rig fit on the trial's full-resolution
  external start image, refined per trial on its wrist frames (below).
- Arm: the recorded joints, interpolated to the middle of the frame's exposure
  (`trace.npz` time stamps, camera age, the trial's exposure from `episode.json`).

Twin: the same state rendered in the reference scene `wood049` with the rig geometry:
the calibrated camera pose (in the arm model), the real camera's calibrated focal
length and principal point for the 224 px crop, and the table on the calibrated
plane from `extrinsics.json` (2.2° rise in the arm's frame) with object and goal
marker resting on it.

Lift-Cube cube refinement: Push-T fits the T on the policy's own camera, so a small
calibration error of that camera enters fit and render alike. The cube is measured
on the external camera but seen by the wrist camera, whose pose follows from the arm
and the wrist calibration; the two disagree by about 6 mm, which the wrist camera
sees from ~10 cm as 8–12 px. So the cube's x, y is fitted per trial on its wrist
frames (2 mm grid over ±10 mm, then 1 mm over ±2 mm, maximizing the mean IoU between
the twin's cube and the wrist frames' red segmentation), starting from the external
fit. The corrections are systematic (median x −5 mm, y +4 mm) and listed per frame in
`features/pairs_lift_cube.csv`. Joint timing is not the cause: shifting the joint
time by ±40 or ±80 ms lowered the IoU.

A pair is kept when
1. the rig fit of the object is reliable (its own IoU ≥ 0.8; Push-T, Chain Pushing),
   and
2. the object is in view in the twin, and
3. the IoU between the twin's object mask and the real frame's color segmentation
   is ≥ 0.8.

Not checked: the goal tape (IoU recorded; a 1 px offset halves a thin outline's IoU)
and the arm (it follows from the recorded joints and the calibrated camera;
`features/pair_overlays_<task>.png` shows real, twin and their blend for 12 random
kept pairs). Every candidate frame with its outcome: `features/pairs_<task>.csv`;
counts per variant and goal: `features/pairs_summary_<task>.csv`.

Counts per task (candidates, rejections by reason, kept pairs, per variant):
`features/table_pairs.{tex,csv}`, generated with the other tables.

The real frames form one pool shared by all variants; means are over the pool, each
frame counted once; CIs resample trials.

### 3. Linear probe

- Ridge regression (α = 1; 0.01–100 gave the same error) on standardized features,
  the vector the policy head receives.
- Targets:
  - Push-T: the T's x, y and yaw in the arm's base frame (yaw as sin, cos), the state
    a state policy acts on. The external camera is static, so the image fixes it.
  - Lift-Cube: the cube relative to the gripper center in the gripper frame (x, y,
    z), the main target: the wrist camera moves with the arm, so its image fixes
    the cube only relative to the camera. The cube's x, y in the arm's base frame is
    reported as a check (`target` = `cube_world`); without the arm pose it cannot be
    read from a wrist image.
  - Chain Pushing: the chain's pose in the arm's base frame, center x, y (the middle
    link's center), the middle link's yaw and the two hinges (angles as sin, cos).
    The chain is symmetric and the task's overlap takes the better end-to-end
    ordering, so each prediction is scored against the ordering of the true chain
    closer to it (reversed: yaw + π, hinges swapped and negated). Also reported:
    `keypoint_error_mm`, the mean distance of ends and hinges, the behavior table's
    final-distance measure. Main error, as for the other tasks: the position error.
- Reported twice: clipped to the range of positions in the probe's training states
  (`probe` = `linear`) and unclipped (`linear_unclipped`, the textbook probe); a
  k-nearest-neighbour probe (k = 10, distance-weighted, `knn`) as a nonlinear
  reference. Figures use `linear`. Why clip: a linear map is unbounded, and a few
  unfamiliar images were otherwise predicted metres away.
- Three errors per variant: the held-out simulated episodes (`sim_test`), the
  twins (`sim_twin`) and the real frames (`real`); reference: predicting the
  training mean (`mean_baseline`). Main error: position error in mm. CIs resample
  episodes (held-out) or trials (twins, real); real / twin resamples trials with
  both together.

### 4. Feature distance

D_state: cosine distance between each twin and a random twin from a different trial
(seed 0). D_real: between each real frame and its twin. r_real = D_real / D_state.
`camera_gap_<task>.csv`: the twins rendered twice with one fixed appearance, with the
policy's training camera on the flat table and with the rig geometry; D_camera
relative to D_state shows how much the camera geometry alone moves the features.

### 5. HiResCAM

Per action dimension |Σ channels gradient ⊙ activation|, averaged, upsampled; the
top pixels, as many as the mask (gripper, object, goal marker, rendered from the
twin's state) has, against that mask (Jaccard), on both images of every pair. Maps
are stored divided by one scale per variant (AFA maps reach only ~1e-7).

### 6. Why features shift on real images (`analysis.mechanism`)

Two checks on the same pairs, deployed seeds, the policy head's input features; no
training. σ = 0 and the unchanged images reproduce the stored D_real, D_state and
r_real exactly (checked in the code), with the same D_state partners.

- Blur test (high-frequency detail): both images of every pair Gaussian-blurred at
  the 224 px input, σ ∈ {0, 0.5, 1, 2, 4} px (kernel 2⌈3σ⌉ + 1, reflected edges,
  rounded back to uint8); D_real, D_state (both twins blurred) and r_real per σ.
  Reference: only the real image or only the twin blurred (σ 1, 2); there D_state
  uses the twins as fed.
- Background swap: foreground = the twin's whole arm and gripper, object and goal
  marker, dilated by 3 px (covers the gripper's calibration offset at the pair
  IoU ≥ 0.8). Composite A: real pixels inside, twin pixels outside; D_foreground =
  D(A, twin), D_background = D(real, A). Composite B, the reverse: D(real, B) and
  D(B, twin). Shadows lie outside the mask and count as background. Features are
  not additive: D_foreground and D_background need not sum to D_real, so the sum
  is reported next to it.
- Cube Lifting: 245 pairs (about 3 per trial) from the wrist camera, so its
  background is the table close up; its numbers rest on few frames.
- Foreground split (`analysis.foreground_split`): which part of the real foreground
  moves the features. Each part of the real frame alone is pasted onto the twin and
  compared with it, as a share of D_real: the arm and gripper (the twin's robot
  mask, 3 px), the cables, the object and goal (their masks, 3 px, without the arm),
  arm with cables, all three. The render has no cables: cable pixels are those
  within 20 px of the arm mask that are darker than 0.35 of that band's median in
  the real frame, where the twin is brighter than 0.6 of its own (table there; this
  leaves out the dark space behind the table and the twin's shadows). In a few
  frames the far table edge, which ends slightly earlier in the real frame, enters
  the cable mask.
- Misalignment and appearance (`analysis.alignment`, `analysis.appearance`;
  exploratory). Real offset per pair: the shift (±15 px) of the twin's object or arm
  mask that best overlaps the real segmentation (object: color as in the rig fit,
  Cube Lifting the wrist red; arm: dark pixels near the twin's arm), and the
  centroid offset. Offsets rendered on the fixed-appearance twins (all pairs in one
  pass in their order, which reproduces the stored fixed twins exactly, checked):
  the object moved 1–10 mm in a random direction (yaw kept), the gripper center
  moved 2–20 mm by a random joint change scaled through the arm's Jacobian, upward;
  the twin image shifted 1–4 px (reflected edges). On the Cube Lifting wrist camera
  the arm moves the camera, so the fingers do not move in the image and the arm
  offset has no mm value. Appearance on the stored twins inside the dilated (3 px)
  masks; the mean-color condition moves each pair's twin part to the real part's
  measured mean (object: hue difference, saturation and brightness ratios; arm:
  saturation and brightness differences, the rendered arm being nearly black). The
  aligned paste shifts the real frame by the measured best shift before pasting the
  part: real appearance at the twin's position.

  Findings (D / D_state, Scratch CNN against its r_real; Cube Lifting 0.62, Push-T
  0.81, Chain Pushing 0.83). Measured object offsets are 1 px median (p90 1.5–3 px;
  1.4 mm on Cube Lifting, 3.5 mm on the push tasks). At those offsets the CNN moves
  0.003–0.03, the Scratch ViT less; a 1–2 px image shift gives at most 0.016, a 20 mm
  gripper offset at most 0.22 (Cube Lifting, wrist camera). Aligning the pasted real
  part does not lower its shift (Push-T arm 0.83 aligned, 0.83 unaligned; Cube
  Lifting cube 0.43 against 0.42). Misalignment explains under 5 % of the CNN's real
  shift. Mild brightness, hue and gamma edits stay below 0.02. Two appearance changes
  reach the CNN's real scale, both on the object: saturation × 0.8 (Push-T 0.32, Chain
  Pushing 0.51; × 1.2 gives 0.003, a one-sided response) and on Chain Pushing the
  chain moved to its real mean color (0.54, above the real chain's 0.33). The real
  arm's mean color gives the CNN 0.13–0.15 against 0.54–0.84 for the real arm pasted;
  the rest of the arm's effect is not mean color (texture, specular highlights,
  silhouette: the arm masks overlap at IoU 0.3 on the push tasks, 0.32 after the best
  shift, so the arm segmentation and the twin's arm shape are uncertain). The ViT's
  arm mean-color condition (0.04–0.14) exceeds its real arm paste (0.01–0.02):
  recoloring to the mean is not a subset of the real appearance.
