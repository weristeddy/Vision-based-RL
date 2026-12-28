# Results chapter: figures, tables and their data

Cube Lifting (`lift_cube`), Push-T (`push_t`) and Chain Pushing (`push_chain`),
behavior, feature analysis and prediction alike.

Code: `src/vbrl/analysis/` on top of commit `ff7e9a4` (uncommitted when this was
written, 2026-12-12). Every compute script skips work that exists unless given
`--force`; every plot or table script reads only the CSVs (and, for HiResCAM, the
saved maps) and runs in seconds.

```bash
# behavior data (W&B, re-evaluations in artifacts/evaluation/, real-robot results)
uv run python -m vbrl.analysis.behavior --task lift_cube --task push_t [--force]
uv run python -m vbrl.analysis.real_fits [--task push_t] [--force]   # CPU, hours
uv run python -m vbrl.analysis.control [--task push_t] [--force]     # GPU
uv run python -m vbrl.analysis.top_contact [--task push_t]          # after probe_data
uv run python -m vbrl.analysis.error_tolerance [--task push_t]      # GPU
uv run python -m vbrl.analysis.replay [--task push_t]
uv run python -m vbrl.analysis.error_tolerance --saturation [--task push_t]
uv run python -m vbrl.analysis.color_match [--task push_t]
# feature dataset, measures and their summaries, per task
uv run python -m vbrl.analysis.dataset --task push_t          # real frames and twins
uv run python -m vbrl.analysis.probe_data --task push_t       # the probes' 50,000 states
uv run python -m vbrl.analysis.feature_analysis --task push_t
uv run python -m vbrl.analysis.feature_summary --task push_t
uv run python -m vbrl.analysis.probe_shift [--task push_t]
uv run python -m vbrl.analysis.camera_gap [--task push_t]
uv run python -m vbrl.analysis.action_gap [--task push_t] [--force]
# why features shift on real images: blur test and background swap (all tasks)
uv run python -m vbrl.analysis.mechanism [--task push_t] [--force]
uv run python -m vbrl.analysis.foreground_split [--task push_t] [--force] [--sheet-only]
uv run python -m vbrl.analysis.arm_mask [--task push_t]               # before alignment
uv run python -m vbrl.analysis.alignment [--task push_t] [--force]    # before appearance
uv run python -m vbrl.analysis.appearance [--task push_t] [--force]
uv run python -m vbrl.analysis.colors [--task push_t] [--force]
uv run python -m vbrl.analysis.camera_filter                      # after colors, GPU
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
  (Push-T `final_success`, overlap ≥ 0.90 at the last step) plus the mean real
  final overlap or distance over the 15 trials, as `table_failure_modes`, the
  Spearman ρ and the predictors use.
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

- Final distance to the goal (`table_main`, sim mean ± std and real mean): Cube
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
| `training_time_<task>.csv` | wall clock per run (W&B `_runtime`, training and the evaluation after it in the same job), every student seed and the teacher; R3M L3 + AFA (Push-T) and the Chain Pushing students included. `peak_vram_gb`: W&B system metric `system/gpu.<i>.memoryAllocatedBytes` (NVML, memory allocated on the device, 10⁹ bytes), the peak per GPU up to the run's last training log (`Perf/total_fps`; the evaluation afterwards excluded), averaged over the run's GPUs |
| `fig_seeds_<task>.{pdf,csv}` | appendix: every seed's outcome in the training distribution (filled) and the reference scene (open) with the mean over seeds, and the teacher's learning curve |
| `control_<task>.csv` | control experiment, one row per episode: the teacher and the deployed seed of every student started from the real trials' fitted starts and goals (below), success, final overlap and maximum overlap (Cube Lifting: final distance) at the training and the real trial length |
| `table_training_time.{tex,csv}` | per task and variant, mean over seeds: wall clock (`runtime_h`) and peak allocated GPU memory (`peak_vram_gb`) from `training_time_<task>.csv`, teacher below the line; the header gives the students' iterations, the note the teachers' |
| `table_control.{tex,csv}` | the control experiment per policy, task and length: success, final overlap, maximum overlap (Cube Lifting: final distance), mean over episodes ± std over configurations |
| `real_frames_<task>.csv.gz` | the pushing tasks' rig fit on every 5th external frame of every real trial: pose, fit IoU, reliable, overlap with the trial's goal |
| `failure_modes_trials.csv` | per real pushing trial: largest overlap over its reliably fitted frames and the end still, final overlap, largest move of the object's center from its first fitted frame, and the four flags below |
| `table_failure_modes.{tex,csv}` | per variant: pushing tasks: trials where the object moved < 2 cm, maximum overlap < 50 %, progress lost (maximum ≥ final + 10 points), successes, mean maximum and final overlap; Cube Lifting, exclusive: never held, held then lost, held at the end but not within 5 cm of the goal, success, mean final distance. No reach class: the cube's start fit puts some trials 4–19 cm from the gripper whose wrist images show the cube at the fingers; most never-held trials lower the gripper away from the cube |
| `real_frames_lift_cube.csv.gz` | every 5th step and the last of every Cube Lifting trial: the gripper center's distance to the cube's start (fitted on the start image), held, distance to the goal. Held: the fingers stopped more than 8 mm short of the sent gripper position and still (< 0.01) for at least 10 steps (0.5 s; the cube is 19 mm wide). The robot's own `holding` flag (closing command, fingers > 4 mm apart) also fires on an empty gripper still closing: with it, 9 Scratch CNN and 11 DINOv2 trials counted as held then dropped, against 2 and 1 checked in the wrist images. The last wrist frame of all 58 real successes shows the cube between the fingers |
| `table_attribution.{tex,csv}`, `attribution_trials.csv` | why real trials fail, per variant and outcome: the trials, the deployed policy's simulated success from those trials' starts and goals (control experiment, real trial length) and the trials' action gap (mean ‖π(real) − π(twin)‖ over the trial's pairs / the variant's mean ‖π(twin_i) − π(twin_j)‖). A failure the policy does not make in simulation from the same start is a reality gap; with a large action gap it is visual, with a small one the dynamics |
| `top_contact_<task>.csv.gz` | pushing tasks, per frame: the finger pads' corners (arm model, recorded or simulated joints) against the object's parts: over a footprint, on the top face (over it and less than 2 mm above), within 3 cm beside it, the lowest pad's height above the table. Real: every fitted external frame (an unreliable fit takes the trial's last reliable pose up to 1 s old), heights above the calibrated table plane; sim: the probe data's rollout half (the deployed students in the training distribution), flat table |
| `table_top_contact.{tex,csv}` | per variant, sim against real: share of frames over the object, on its top face, and the median pad height while pushing from the side. The real heights go down to −5 mm (p10) against the calibrated plane, so arm kinematics and table plane disagree by a few mm: treat heights as ±5 mm; the over-the-object share does not depend on them |
| `error_tolerance_<task>.csv`, `table_error_tolerance.{tex,csv}` | pushing tasks, Scratch ViT and DINOv2 + AFA from the real trials' starts (control experiment), the policy's image shifted by 0, 2, 4 or 8 px (one of 8 directions per episode, 16 episodes per start; ~3–4 mm per px on the external camera): how much a systematic perception error costs on each task |
| `saturation_<task>.csv`, `color_match_<task>.csv`, `color_match_calibration_<task>.csv`, `table_color_tests.{tex,csv}` | pushing tasks, Scratch ViT, Scratch CNN and DINOv2 + AFA from the real trials' starts (control experiment, 16 episodes per start): the policy's whole image desaturated (× 1.0, 0.9, 0.8, 0.7; the chain recordings show the same table at 0.40 saturation against Push-T's 0.50), and object and goal pinned to their measured real color (calibrated: 30 albedos of the training centre's hue with scaled saturation and brightness, each rendered over 16 training states, the one closest to the real frames' mean saturation and brightness kept; the hue stays the training one, 18° off the real chain tape). Chain Pushing: the desaturated image leaves the Scratch ViT at 78 % (the CNN 73 → 59 % at × 0.8), the real object and goal colors drop it to 54 % and the CNN to 0 %; Push-T: neither changes them |
| `replay_<task>.csv.gz`, `table_replay.{tex,csv}` | the real trials' commanded arm targets replayed open loop in simulation (teacher's State task, same controller, delay and ramp) from each trial's fitted start, on the flat training table and on the rig's calibrated plane (2.2° rise, 6–20 mm above the flat table at the objects); simulated against fitted real object position per frame. Objects agree until the first contacts (~4 mm), then diverge within seconds on both tables: contacts are too sensitive to replay open loop, so this check does not single out the table geometry |
| `fig_real_rollouts.{pdf,csv}` | start, middle and end frame of chosen real trials (external camera, Cube Lifting wrist camera): per task the best successful Scratch ViT trial (Chain Pushing has none: its best trial) and the median Scratch CNN failure, on Chain Pushing also the trial that lost most overlap; the CSV lists them |

### features/

| file | thesis item |
| --- | --- |
| `fig_features.{pdf,csv}` | the feature analysis in one figure: per task (columns) the linear probe's position error in cm (twin open, real filled, mean baseline dashed; own axis per task), r_real as bars (dashed at 1), and the HiResCAM Jaccard (twin, real; 0–1); bootstrap 95 % CIs over trials |
| `fig_features_probe_distance.{pdf,csv}` | the same without the Jaccard row (probe error and r_real), 10 cm high |
| `table_features_appendix.{tex,csv}` | every variant (DINOv3 + AFA included): probe error per component (position, yaw, hinges) on twins and real frames, Jaccard on twins and real frames, r_real, D_real, D_state, each with its CI |
| `fig_feature_overview.{pdf,csv}` | overview across tasks: linear probe error (twin open, real filled) in % of the mean baseline, and r_real as bars, per variant; bootstrap 95 % CIs over trials as error bars |
| `fig_feature_overview_probe.{pdf,csv}` | the probe row alone |
| `fig_feature_overview_distance.{pdf,csv}` | the r_real row alone |
| `table_pairs.{tex,csv}` | real-frame selection per task (one column per task): candidates, rejections by reason (fit unreliable, arm beyond its home distance, object out of view, IoU below 0.8), kept pairs, kept pairs per variant; below, Chain Pushing's goal probe: pairs whose goal is not in view, kept pairs, trials with a kept pair, kept pairs per variant |
| `pairs_summary_<task>.csv` | real-frame selection per variant and goal; Chain Pushing adds `goal_world_not_visible`, `goal_world_kept_pairs` and `goal_world_trials_with_pairs` |
| `pairs_<task>.csv` | every real frame considered: trial, step, object/goal IoU with its twin, kept, reason |
| `probes/probe_per_image_<task>.csv.gz` | one row per held-out state (with its source, rollout or uniform) and per pair image (twin, real), per probe and the mean baseline: true and predicted state, error per component, trial, step; not in git, rebuilt by `analysis.feature_analysis` |
| `probes/probe_summary_<task>.csv` | per target and set (held-out sim, twin, real, mean baseline): mean, CI, median; real / twin ratio |
| `probes/probe_shift_<task>.csv` | scene against states: held-out states rendered in `wood049` (scene only) and the pairs' states rendered in the training woods (states only). With the 50k protocol held-out and twin errors match, and the scene changes the error by 0–2 mm (Scratch ViT, linear: Push-T 22 → 20 mm, Chain Pushing 26 → 25 mm); Chain Pushing also for the goal shape (`target`), on the states and pairs that show the goal |
| `probes/fig_probes.{pdf,csv}` | linear probe error per variant on held-out simulated states, twins and real frames, with the mean baseline |
| `probes/table_probe_components.{tex,csv}` | error of all three probes per pose component (x, y, z or yaw, hinges, position, keypoints), held-out / twin / real, with the mean baseline on all three; Chain Pushing's goal shape as its own block (`target` = `goal_world`) |
| `probes/table_probe_models.{tex,csv}` | position error, mean (median), of the linear, kNN and MLP probe on held-out states, twins and real frames; Chain Pushing's goal shape as its own block |
| `probes/probe_settings_<task>.csv.gz` | the settings cross-validation chose: ridge α, k of the kNN, epochs of the MLP, per variant and target |
| `probes/table_coverage.{tex,csv}` | is the twin gap a coverage gap? Nearest training state (80 % split) of every held-out state and every twin, by object pose (chain shape included) and gripper center (positions in 5 cm units, angles as sin and cos); twins within the held-out states' 90th percentile count as close. Linear probe position error on held-out states, all twins, close and far twins, and the share of close twins; Chain Pushing's goal shape by its goal pose on the states and pairs that show it, with the states and pairs that do not (`states_not_visible`, `twins_not_visible`) |
| `probes/hinge_coverage.csv` | share of chain states with a hinge beyond ±80°: real pairs, every reliably fitted real frame, the probe data and its two halves; the same for the goal shape (`goal:` rows: pairs that show it, the three real goals, the probe states that show it) |
| `probes/fig_chain_fits.{pdf,csv}` | 20 random real Chain Pushing pairs, cropped around the chain: the fitted chain's outline (magenta), its first (red) and last (blue) link |
| `probes/fig_goal_fits.{pdf,csv}` | the same for the goal: 20 random pairs that show the goal, the trial's fitted goal footprint (the tape's inner edge) |
| `probes/table_probe_goal.{tex,csv}` | Chain Pushing's goal-shape probe (linear): position, yaw and mean hinge error on twins and real frames per variant, over all pairs and per real goal with the number of pairs, and the mean predictor (training mean); means in the `.tex`, bootstrap CIs over trials in the CSV |
| `probes/fig_probes_goal.{pdf,csv}` | `fig_probes` for the goal shape |
| `probes/goal_visibility_push_chain.csv` | per pair: the twin's goal-mask pixels (the rule) and the real frame's green tape pixels inside the trial's goal outline dilated by 4 px (the check), with both visibility flags |
| `probes/probe_data_visibility.csv` | per task, state target and source of the probe data (student rollouts, uniform draws): states, dropped because the target's part is not in view, kept, kept in training and held-out |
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
| `hirescam/fig_saliency_main.{pdf,csv}` | main text, Section 5.2.3: one pair per task (Cube Lifting, Push-T, Chain Pushing), in `fig_saliency`'s style: per task a row of HiResCAM maps over the grey image and a row of top pixels against the mask (as many as the mask has) with the Jaccard; columns the real image (below it the mask), then the Scratch CNN, the Scratch ViT and DINOv2 + AFA on twin and real; one map scale per variant and task, shared by twin and real (99th percentile of the two maps). The pair by a fixed rule: candidates are pairs with gripper, object and goal (Cube Lifting: gripper and cube) each ≥ 20 px of the twin's masks and no two within 2 px (the goal as its filled footprint); score = Σ over the three variants and both images of |J − the variant's mean J on that image and task| / its std; the lowest score, within 5 % the larger object. The CSV lists the three best-ranked candidates and the chosen one with their six Jaccard values, the task means, score, rank and scales |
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
| `mechanism/split_composites_<task>.png` | 10 random pairs: real, twin, masks painted on the real frame (arm magenta, cables cyan, object and goal yellow), then the composites arm, cables, arm with cables, object and goal |
| `mechanism/table_arm_cables.{tex,csv}` | share of D_real of the real arm alone, the cables alone and arm with cables, each pasted onto the twin, with CIs |
| `mechanism/colors_<task>.csv.gz` | mean HSV of object and goal marker per image: every real pair (the twin's mask eroded by 2 px, inside the real color segmentation) and 2,000 probe states rendered in the training distribution (exact masks) |
| `mechanism/table_colors.{tex,csv}` | per task, part and channel: real mean, its p10–p90, the training renders' 5–95 % range and the percentile of the real mean among them (hue relative to the training circular mean) |
| `mechanism/camera_filter_push_chain.csv`, `mechanism/camera_filter_colors_push_chain.csv`, `mechanism/table_camera_filter.{tex,csv}` | the real Chain Pushing frames corrected to the Push-T recordings' camera colors: one gain per channel in linear RGB (white balance and exposure) that gives the chain recordings' table (outside the twins' arm, object and goal masks dilated by 6 px, below row 70) the Push-T recordings' table color (R 0.93, G 0.80, B 0.65). Every deployed student, original and filtered against the twin: linear probe error (refit as in `feature_analysis`) for position, yaw and both hinges and the action gap, bootstrap CIs over trials; the colors file has the object's and goal's saturation and brightness before and after with their training percentile, and the gains |
| `mechanism/fig_<blur\|misalignment\|appearance>_appendix.{pdf,csv}`, `fig_foreground_split_shares_appendix.{pdf,csv}` | appendix versions: every variant, DINOv3 + AFA included, all three tasks |
| `action_gap/action_gap_pairs_<task>.csv.gz` | per pair and deployed student: ‖π(real) − π(twin)‖, ‖π(twin) − π(twin of a random other trial)‖, ‖π(twin) − teacher(state)‖ (mean actions, same proprioception and goal) |
| `action_gap/action_gap_summary_<task>.csv` | their means with trial-bootstrap CIs, and the action gap = mean ‖π(real) − π(twin)‖ / mean ‖π(twin_i) − π(twin_j)‖ (as r_real) |

### prediction/

| file | thesis item |
| --- | --- |
| `predictors.csv` | one row per task and variant: every predictor and the real outcome (deployed seed for every feature measure): sim outcome per scene as mean over the three seeds and as the deployed seed's value (`*_deployed`); linear probe position error on sim_test, sim_twin and real, and real / twin; D_real, D_state, r_real; Jaccard on twins and real; action gap, ‖π(real) − π(twin)‖ and ‖π(twin) − teacher‖ |
| `table_rho.{csv,tex}` | Spearman ρ of every measure in `predictors.csv` with the real outcome (Cube Lifting: mean final distance; pushing: mean final overlap), main variants, per task and pooled over the within-task ranks. Measure and outcome are oriented (`better` column) so that a positive ρ ranks the variants like the real outcome; D_state is oriented as higher is better. Bootstrap 95 % CI over variants (pooled: resampled within each task, ranked again), 1,000 resamples; `*_resamples_kept` counts resamples with no constant column |
| `fig_prediction.{pdf,csv}` | round 2: `uv run python -m vbrl.analysis.plots.fig_prediction` |

## Behavior: control experiment and real failure modes

Control experiment (`analysis.control`): the teacher and the deployed seed of every
student (DINOv3 + AFA included) in simulation, started from the real trials' start
and goal configurations: per trial the object as fitted on its start image (Push-T
x, y, yaw; Chain Pushing also the hinges, clipped to the simulator's ±95°; Cube
Lifting the cube's x, y and yaw on the external start image plus the per-trial
wrist-frame correction of `pairs_lift_cube.csv`), the trial's goal, the arm at home.
Students run their own 15 trials' configurations (3 goals × 5 starts; trials with an
unreliable start fit are left out), the teacher every trial's. 32 episodes per
configuration, the training distribution's appearance randomization
(`real_texture_wood`, play config, seed 0). One rollout of the real trial's length
(Push-T 20 s, Chain Pushing 30 s, Cube Lifting 20 s) is read at the training length
(10 s, 15 s) and at the end; an episode that terminates early keeps its last values.
Success as in training (Push-T `final_success`, Chain Pushing `chain_final_success`,
Cube Lifting `held_at_goal`, all at the last step); maximum overlap over the
episode's steps up to that length.

Real failure modes (`analysis.real_fits`, `plots.table_failure_modes`): the rig fit
on every 5th external frame of every pushing trial; frames with a reliable fit
(IoU ≥ 0.8) count. Maximum overlap: over those frames and the end still; final
overlap: the end still's (`results.csv`). Moved < 2 cm: the object's center never
farther than 2 cm from its first fitted frame. Progress lost: maximum overlap at
least 10 points above the final overlap.

## Large data (not in git)

`artifacts/analysis/<task>/`: `manifest.json` (states, pairs, split seed, deployed
seeds, real-frame source), `dataset/` (states, rendered train/test, real frames and
their twins), `features/<variant>.npz`, `hirescam/<variant>.npz` (maps per pair) and
`hirescam/pairs.npz` (both images and the mask of every pair).

## Feature analysis: data and method

Each measure is computed for the deployed seed of every variant (the seed run on the
robot, `ckpts/deployment/<task>/policies.json`). All variants see the same images.

### Sampling rule (real frames)

Every 5th control step (0.25 s at 20 Hz), for as long as the object's true state is
known, and only while the arm is between home and the object: the gripper center no
farther from the object, in the table plane, than at the home pose
(`pairs.within_home`, with 1 cm slack so the arm at home passes; frames where the arm has moved off beyond home show nothing the
task needs). The probe data follows the same rule, so twins and probe states cover the
same arm range.

- Push-T: the whole trial, 20 s. The T's pose is fitted on every frame from the
  policy's own camera, so the moving T is known throughout.
- Chain Pushing: as Push-T, over the whole 30 s trial; the chain's pose (center x,
  y, center link yaw, two hinges) fitted on every frame of the external camera, the
  policy's own.
- Cube Lifting: until the gripper center comes within 3 cm of the cube (its
  measured start position). The cube is measured once, on the start image; that pose
  holds only until the gripper touches it, after which the cube moves with the
  gripper and nothing measures it. The cube is never held in any frame.

The Cube Lifting approach lasts only about 1–1.3 s, so it yields about 5 frames per
trial against Push-T's 80; the real test pool is smaller for Cube Lifting.

Consequence for r_real: it is normalized by the task's own state variety (D_state),
which differs between the tasks (a static external camera over a 20 s push against a
wrist camera over a 1 s approach). r_real ranks variants within a task; across tasks,
compare D_real itself.

### 1. Simulated probe data (`analysis.probe_data`)

50,000 states per task, one protocol for all tasks:

- Half from rollouts of the deployed seed of every main-variant student (Push-T and
  Chain Pushing 7 incl. R3M L3 + AFA, Cube Lifting 6; DINOv3 + AFA, appendix only, is
  measured on the same data but contributes no rollouts), each student an equal share;
  play config in the training distribution (`real_texture_wood`, the task's own
  starts and goals), seed 0, every 5th step, episodes of the real trial's length
  (Push-T 20 s, Chain Pushing 30 s, Cube Lifting 20 s).
- Half drawn uniformly over the state range: object and goal from the task's own
  draw, its x, y range widened to every real object position (each reliably fitted
  frame; Cube Lifting the cube's start) and goal plus 2 cm (`probe_data.real_ranges`;
  the robot pushed objects up to y ±0.4 m), so the real edge states lie inside the
  data, not on its border; yaw uniform; chain hinges uniform within ±95°, the joint
  limit; the cube at rest. The arm: joints uniform within the soft joint limits (Cube
  Lifting also the gripper), kept when it passes the home rule above and no robot geom
  touches the table or the object (`probe_data.Arm`, one pool of 400,000 poses).
- Both halves keep only states that pass the home rule. Cube Lifting, as on the
  robot: rollouts stop at the gripper center's first approach within 3 cm of the
  cube, uniform states keep the gripper center more than 3 cm from it. Both halves keep only states with the object in view (at
  least 20 object pixels in the rendered image), as for the real frames: for each
  state kept two candidates are rendered, and the in-view ones drawn at random.
- Rendered once with the rig geometry (below) and the training distribution's
  random appearance.
- Split 80 % / 20 % by episode (seed 0; a uniform state is its own episode): the
  probes are fitted on the 80 %; the 20 % is the held-out simulated test set.
- The earlier 5,000-state data (rollouts started like the real trials) is kept in
  `artifacts/analysis/<task>/dataset/before_probe_protocol/`.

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
   is ≥ 0.8, and
4. the arm is between home and the object (the home rule above).

Kept pairs: Cube Lifting 233, Push-T 3,337, Chain Pushing 2,025 (before the home rule
245, about 4,600 and 3,915).

Not checked: the goal tape (IoU recorded; a 1 px offset halves a thin outline's IoU)
and the arm (it follows from the recorded joints and the calibrated camera;
`features/pair_overlays_<task>.png` shows real, twin and their blend for 12 random
kept pairs). Every candidate frame with its outcome: `features/pairs_<task>.csv`;
counts per variant and goal: `features/pairs_summary_<task>.csv`.

Counts per task (candidates, rejections by reason, kept pairs, per variant):
`features/table_pairs.{tex,csv}`, generated with the other tables.

The real frames form one pool shared by all variants; means are over the pool, each
frame counted once; CIs resample trials.

### 3. Probes

- Inputs: the standardized features the policy head receives.
- Three probes per variant and target, fitted on the training 80 %:
  - linear: ridge regression, α ∈ {0.1, 1, …, 10⁵} chosen by 5-fold
    cross-validation grouped by episode;
  - kNN: distance-weighted, k ∈ {1, 2, 5, 10, 20, 50} chosen the same way;
  - MLP: one hidden layer of 256 ReLU units, Adam (lr 10⁻³, batch 256), early
    stopping on a held-out 10 % of the training episodes (patience 20 epochs), best
    weights kept.
  Targets are standardized for fitting; the chosen settings are in
  `probes/probe_settings_<task>.csv.gz`. Predicted positions are clipped to the
  training range (a linear map is unbounded; a few unfamiliar images were otherwise
  sent metres away). Figures use the linear probe.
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
    closer to it (reversed: yaw + π, hinges swapped and negated), on every set alike.
    The labels the probes learn read every chain from the end that puts the centre
    link's yaw within ±90° (`probes.canonical`): the two ends look alike in the image,
    and with the simulator's fixed link order each image carried two labels, which a
    probe averages (Scratch ViT, held-out: yaw 38° → 14°, hinges 31° → 17°).
    Also reported: `keypoint_error_mm`, the mean distance of ends and hinges, the
    behavior table's final-distance measure. Main error, as for the other tasks: the
    position error.
  - Chain Pushing, goal shape (`target` = `goal_world`): the goal is given to the
    policy only as the outline in its image, so the goal shape belongs to the state
    the policy has to read.
    - **Same as the chain:** components (center x, y, middle link's yaw, two hinges),
      conventions (`canonical`, both orderings), probes, split and reference.
    - **Labels:** the goal stored with each probe state; for the pairs, the trial's
      fitted goal, from which the twin was rendered.
    - **Visibility:** an IN_VIEW target (`probes.IN_VIEW`), so it is fitted and scored
      only on states and pairs whose goal mask has at least `MIN_PIXELS` pixels.
      - The probe states: their rendered goal masks (training scene, rig geometry; the
        arm and the chain occlude). That keeps 49,265 of 49,997 states: 732 dropped, 724 of them uniform draws with the
        goal outside the image, 0–3 per student's rollouts; 38,921 for training and
        10,344 held out (`probes/probe_data_visibility.csv`).
      - The pairs: the twin's goal mask, as the object's visibility reads the twin's
        object mask (`dataset.build`). That keeps all 2,025 pairs.
      - Check on the real frames: the rig's green segmentation inside the trial's
        projected outline, dilated by 4 px (`probes/goal_visibility_push_chain.csv`).
        It agrees on all 2,025 pairs; the fewest goal pixels are 120 in a twin and
        149 on a real frame.
    - **Real goals:** each real goal was laid once and kept for all its trials, so the
      real pairs show only three goal shapes, each in many frames (goal1 629, goal2
      813, goal3 583 pairs). The held-out simulated states cover the whole goal range.
    - **Reference:** as for the chain, the mean predictor is the mean target of the
      training 80 % of the probe states (`feature_analysis.probe_rows`), never of the
      pairs. On the pairs it scores 101 mm, 33° yaw and 67° mean hinge error; per goal
      it swings from 10° to 81° in yaw, as the three shapes lie near or far from the
      training mean. Its held-out value (179 mm, 47°, 48°) is the reference over the
      whole range.
    - **Results** (`probes/table_probe_goal`, linear probe, twin → real, mean over
      pairs):

      | Variant | Chain: position, yaw, hinges | Goal: position, yaw, hinges |
      |---|---|---|
      | Scratch ViT | 22 → 43 mm, 20° → 36°, 25° → 46° | 30 → 47 mm, 25° → 30°, 32° → 47° |
      | DINOv2 + AFA | 25 → 50 mm, 31° → 34°, 53° → 53° | 39 → 42 mm, 31° → 35°, 61° → 65° |
      | Mean predictor | 146 mm, 57°, 58° | 101 mm, 33°, 67° |

    - **Scratch ViT:** the goal shape degrades from twins to real frames like the chain
      shape: hinges 32° → 47° against the chain's 25° → 46°. On real frames its goal
      hinges lie below the pairs' mean predictor (67°) but equal the held-out one (48°).
    - **DINOv2 + AFA:** reads the goal's hinges hardly better than the mean even on
      twins (61° against 67°); its goal errors change little from twin to real.
    - **Yaw:** with three shapes the mean predictor's yaw on the pairs (33°) is as good
      as most probes'. The per-goal rows show why: goal2 lies 10° from the training
      mean.
- Three errors per variant: the held-out simulated states (`sim_test`), the twins
  (`sim_twin`) and the real frames (`real`); reference: predicting the training mean
  (`mean_baseline_test` on the held-out states, `mean_baseline` on twins and real
  frames). Main error: position error in mm. CIs resample episodes (held-out) or
  trials (twins, real); real / twin resamples trials with both together.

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
- Cube Lifting: 233 pairs (about 3 per trial) from the wrist camera, so its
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
  Cube Lifting the wrist red; arm: Segment Anything, `facebook/sam-vit-base`,
  prompted with one box per connected part of the twin's arm mask, `analysis.arm_mask`;
  it replaces a dark-pixel rule that missed lit arm surfaces and caught the wall,
  IoU 0.3), and the centroid offset; also the share of the real part inside the
  twin's mask dilated by 3 px. Offsets rendered on the fixed-appearance twins (all pairs in one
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

  Findings (D / D_state, Scratch CNN; its real image gives Cube Lifting 0.60, Push-T
  0.76, Chain Pushing 0.76). The real arm masks (SAM) overlap the twin's at IoU
  0.81–0.85 (0.85–0.88 after the best shift), and 99 % of the real arm lies inside
  the twin's mask dilated by 3 px: the twin's arm geometry is right. Measured object
  offsets are 1 px median (1.3 mm on Cube Lifting, 3.4–3.5 mm on the push tasks), the
  arm's 1.4 px (Cube Lifting 4.1 px, the wrist camera). Aligning the pasted real part
  by its measured offset does not lower its shift (Push-T arm 0.55 aligned and
  unaligned, Chain Pushing arm 0.45, Cube Lifting cube 0.41 against 0.40):
  misalignment does not explain the CNN's real shift. What does is appearance. One
  change reaches the CNN's real scale on its own: the object's saturation × 0.8
  (Push-T 0.34, Chain Pushing 0.53, Cube Lifting 0.06; × 1.2 gives 0.00, a one-sided
  response), and on Chain Pushing the chain moved to its real mean color (0.46). The
  real arm's mean color gives 0.04–0.16, against 0.45–0.55 for the real arm pasted:
  the rest of the arm's effect is texture, highlights and cables, not mean color.

  Chain Pushing's colors (`camera_filter`, `table_color_tests`, `table_colors`): the
  real chain and its tape are less saturated than the training renders (0.77 against
  0.85–1.0, training percentile 0; tape 0.44, percentile 1). Correcting the chain
  recordings to the Push-T recordings' camera colors moves them only to 0.82
  (percentile 2) and 0.51 (percentile 4): most of the difference is the parts
  themselves, not the camera. The correction leaves every student's probe errors and
  action gap where they were (Scratch ViT: position 43 → 42 mm, hinges 49 / 43° →
  50 / 43°, action gap 0.30 → 0.31; DINOv2 + AFA 0.26 → 0.26; Scratch CNN 0.94 →
  0.83, position 262 → 284 mm). In simulation from the real starts, the chain and tape
  in their real colors leave the Scratch ViT at 54 % (78 % in training colors) and
  DINOv2 + AFA at 24 % (32 %), against 0 / 15 on the robot for both. Ruled out: the
  camera settings, for every student, and color as the cause of the Scratch ViT's and
  DINOv2 + AFA's real chain failures. The Scratch CNN stays color-sensitive: the real
  colors drop it to 0 % in simulation.

### 7. Action gap (`analysis.action_gap`)

Per pair and deployed student, the policy's mean action on the real image and on its
twin, with the twin's proprioception and goal for both (the same observation apart
from the image). Action gap = mean ‖π(real) − π(twin)‖ / mean ‖π(twin_i) − π(twin_j)‖,
twin j the random twin of another trial used for D_state, each with its own
proprioception and goal; the paired ratio is bootstrapped over trials like r_real.
Reference: ‖π(twin) − teacher(state)‖, the State teacher (its own run, `TEACHERS`)
on the twin's `teacher` observation group, the label the student was distilled on.
Actions are the policies' raw outputs (before the action scale).
