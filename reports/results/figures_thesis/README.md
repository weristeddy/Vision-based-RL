# Thesis illustrations

```bash
uv run python -m vbrl.analysis.figures_thesis              # uses the cached renders
uv run python -m vbrl.analysis.figures_thesis --force      # renders the simulation again (GPU)
uv run python -m vbrl.analysis.figures_thesis --pair 2284  # panel (a) with another pair
```

- **Caches:** the simulated frames in `artifacts/figures_thesis/frames.npz`, and PNG
  previews at the printed size (300 dpi) in `artifacts/figures_thesis/*_preview.png`.
- **Sources:** every pair, trial, frame, environment and policy run in `sources.csv`.
- **Style:** the repo's plot style. Images have thin light borders; the arrows use one
  accent color; the students' boxes use their variant colors. Images are embedded at
  their full resolution of 224 × 224.

## `fig_intro_overview.pdf` (Chapter 1)

**(a) The same scene in simulation and on the real robot.** One Push-T pair of the
feature analysis (`artifacts/analysis/push_t/dataset/real.npz` and `real_sim.npz`): a
real policy frame and its twin, the same state, external camera, 224 × 224.
- **Rule** (`pair_ranking`), as for the HiResCAM example figure:
  - the candidates are the pairs in which the T, the gripper and the goal are visible
    and no two lie within 2 px of each other (`fig_saliency_main.candidates`, so the
    arm does not cover the T);
  - of those, the pair whose object IoU of twin and real image is closest to the task's
    mean (`features/mechanism/offsets_pairs_push_t.csv.gz`).
- **Chosen:** pair 2434 (`goal3/DinoV2ViTS14-Global/run5`, step 105), object IoU 0.860
  against a mean of 0.860; 1,089 candidates.
- **Alternatives:** `fig_intro_candidates.pdf` shows the next six by the same rule,
  with pair id, trial, step and IoU. To use one, pass `--pair <id>`.

**(b) The study.**
- The state teacher (PPO), distilled with DAgger into the four student families, in
  their variant colors.
- The three tasks as the policies see them: the simulated frames of `fig_tasks.pdf`,
  with "increasing visual demand" underneath.

## `fig_tasks.pdf` (Chapter 4)

**Grid:** a 2 × 3 grid, Cube Lifting (wrist camera), Push-T and Chain Pushing (external
camera), each in the policy's own 224 × 224 view, and a side-view sketch of the rig
beside it.
- **Real robot row:** frame 0 of the Scratch ViT's first real trial of each task
  (`goal1/CompactVit-Svea/run1`), the arm at home.
  - **Display-only filter:** one gain per channel in linear RGB brings each frame's bare
    table to the three frames' mean table color (`gains`). It corrects the differing
    exposure and white balance of the recordings and changes only this figure.
  - **The table:** pixels with a green chromaticity near the median, brighter than the
    30th percentile, so the red object, the green tape and the dark arm and fingers are
    left out.
- **Simulation row:** the same real frame rendered as its twin (`simulate`, the
  pairs' rendering with `dataset.render_set(..., rig=True)`), but in the training scene
  (`real_texture_wood`, random wood and lights):
  - the calibrated camera with the real intrinsics and without the training camera
    jitter, so simulated and real views line up;
  - the calibrated table;
  - the robot at the real frame-0 joints, interpolated to the exposure;
  - the trial's start and goal; Cube Lifting's cube includes the wrist-camera shift
    (`control.configurations`);
  - 32 copies of the state, each with its own textures and lights.
  - **The frame:** each task takes its frame from its own copies (every third,
    offset by its column), so the three table textures differ.
  - **The pick:** of those, the render whose table is closest to the real tables, first
    in color tone (chromaticity), then in brightness (`woodlike`).
  - **Excluded:** a blown-out render with no measurable table, and a greenish wood that
    could be mistaken for the tape. Every copy shows the same state, so its green
    pixels (the rig's tape rule) beyond 1.1 times the copies' quartile plus 20 px come
    from the texture.
  - Cube Lifting's goal lies in the air and is not drawn.
- **Rig sketch** (`rig`, `schematic`), side view in the arm's base frame:
  - the arm at its home pose from the measured robot model (`wxai_measured.xml`);
  - the external and wrist cameras at their calibrated poses, with their fields of view
    down to the table;
  - the table at its calibrated height, drawn flat;
  - the pushing tasks' training range of object positions along x ("workspace").

**No photo:** the repo has no photo of the setup. The full-resolution stills exist only
at a trial's start and end, with the arm at home, and were left out.

## `video_tasks_4k.mp4`, `video_tasks_1080p.mp4` (presentation)

```bash
uv run python -m vbrl.analysis.video_tasks           # uses the cached simulations
uv run python -m vbrl.analysis.video_tasks --force   # simulates again (GPU, ~15 min)
```

**Format:** 3840 × 2160 (and a 1920 × 1080 copy), H.264, 30 fps, real time (one frame
per 20 Hz policy step). Columns are the tasks; the top row is simulation, the bottom row
the real robot; the time is shown top right. Sources: `video_tasks_sources.csv`.

**Real robot row:** the external camera's recording of the trial at 224 × 224, also for
Cube Lifting (recorded alongside the policy's wrist camera), upscaled with Lanczos.
- **Cube Lifting:** the Scratch ViT's best trial, `goal1/CompactVit-Svea/run1` (success,
  7 mm from the goal).
- **Push-T:** `goal3/CompactVit-Svea/run4` (success, 98 % overlap).
- **Chain Pushing:** no trial succeeds. The video shows the trial with the highest overlap
  at any moment (reliable per-frame fits, every 5th step), `goal3/DinoV3ViTS16-AfaFull6/run1`.
  It reaches 70 % at 20.8 s (step 415), and the video ends there; the trial later fell
  back to 21 %.
- **Caveat:** only 29 % of the chain frames have a reliable fit, as the arm often covers
  the chain, so a higher moment cannot be ruled out. The highest end-still overlap is
  66 % (`goal1/CompactVit-Svea/run4`).

**Length:** every column runs as long as Chain Pushing up to its peak, 416 steps; Cube
Lifting and Push-T hold their last frame for the final 0.8 s.

**Simulation row:** the same deployed policy as the real trial, from the trial's
measured start and goal (`control.configurations`; Cube Lifting with the wrist-camera
shift), for the video's number of steps, in the training distribution.
- **Scene:** the textures, lights and colors are drawn as in training. The object and
  goal colors vary only within the rig's measured ranges.
- **Cameras:** the camera jitter is off. A copy of the calibrated external camera
  renders the display at 672 × 672; the policy keeps its own 224 × 224 camera.
- **Episodes:** 24 run in parallel, and each task shows one from its own environments
  (every third, from its column), so the tasks show different textures. The episode
  shown is one that ran to the end and succeeded. Cube Lifting and Push-T pick among those
  by the object's color in the first frame (Cube Lifting the brightest, Push-T the
  darkest), so the cube and the T show different draws of the color range. Chain
  Pushing picks the best outcome.
- **Results:** Cube Lifting succeeds, Push-T ends at 96 %. Chain Pushing's best ends at
  88 %, short of success: no episode of the DINOv3 + AFA policy from this start and goal
  succeeds within 20.8 s.
