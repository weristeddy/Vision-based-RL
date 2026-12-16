# Accuracy of the real pose measurement

The real scene's state comes from one silhouette fit (`rig/measure.py`): the object
and the goal marker on the external camera. It gives the success of the pushing
tasks (1280 × 720 stills), the per-frame poses and probe labels (the policy's 224
crop), and the states the simulated twins are rendered from. This folder holds the
evidence that the fit is accurate:

1. the fit on rendered frames of known poses, every task, object and visible goal;
2. how closely the real images match their rendered twins;
3. the fitting method against AprilTags on real images.

How the twins and the measurement are matched to the rig (cameras, table plane,
robot model, timing, colors), with values, files and commits:
[`calibration.md`](calibration.md).

```bash
uv run python -m vbrl.analysis.measurement_benchmark   # Part 1, ~1.5 h (12 workers)
uv run python -m vbrl.analysis.measurement_pairs       # Part 2, ~1 h
uv run python -m vbrl.analysis.measurement_apriltag    # Part 3, ~3 min
```

Each rebuilds its tables and figures from its CSVs; `--force` re-measures.

## The code measured

Everything runs the functions the real evaluation and the pairs call: `measure_object`
and `measure_goal` through `view_for` (1280 × 720 or the 224 crop), `overlap`, and
`dataset.fit_cubes_in_wrist` for the cube. Nothing in the fit was changed.

**Reproduction check.** At `a6a111a` the code reproduces every stored result exactly:
0 mm, 0°, 0 IoU and 0 pp difference on 20 Cube Lifting start fits (plus the stored wrist
shift), 20 per-frame fits per pushing task (`real_frames_<task>.csv.gz`), 20 end stills
per pushing task (pose and overlap, `results.csv`) and every goal (`goal.json`).

**Changes since the earlier benchmarks** (Push-T `abac611`, Chain Pushing `1813306`;
removed in `e44fd88`):

- object models read from each object XML's collision geoms (the T was built from
  `FOOTPRINT_PARTS`); the cube added with a 90° yaw period;
- Push-T's search refines the three best of 36 yaws, not only the best;
- one workspace window for every task (x 0.05–0.65 m, y ±0.35 m; Push-T's was
  x 0.10–0.60 m, y ±0.30 m);
- thresholds unchanged (chromaticity 0.04, intensity 20, IoU 0.8);
- the chain's overlap is `ChainOverlap`, not the minimum over links (`633847b`);
- the old Push-T benchmark fitted with a view without lens distortion and with a flat
  table, matching its pinhole renders; it did not test the distortion model or the
  tilted table plane that the real fits use. This benchmark does.

## Part 1: accuracy on rendered images

**Calibration used**, as the twins and the real evaluation use it:

- External camera pose: `wxai_measured.xml` (`external_cam`, from
  `artifacts/deployment/extrinsics/extrinsics.json`, 2026-11-11).
- Lenses: `artifacts/deployment/intrinsics/intrinsics.json`.
  - External camera at 1280 × 720: fx 657.05, fy 655.41, cx 632.09, cy 369.35.
  - External camera at 424 × 240: fx 219.02, fy 218.47, cx 209.36, cy 123.12, center-cropped to 224.
  - External camera distortion: k1 −0.053, k2 0.057, p1 −0.0001, p2 −0.0005, k3 −0.019.
  - Wrist camera at 424 × 240: fx 217.67, fy 217.51, cx 208.04, cy 120.43, with its own distortion.
- Table plane: z = −5.211 mm + 0.038442 x + 0.005534 y in the arm's frame (2.2°), from
  `extrinsics.json`.
- Robot: `wxai_measured.xml`, arm at home.

**Setup.**
- The rendering path is the twins' own (`pairs.make_env`, `set_states` with the
  calibrated table plane), scene `real_table`, light randomized as in training, no
  shadows, camera randomization off.
- The camera is rendered at the fit's resolution with the measured intrinsics. The
  D405's distortion is added to each render with `cv2.remap`, from a pinhole render
  4–13 px larger on each side.
- Object and marker are at the center of their measured color ranges, resting on the
  tilted table.
- 512 samples per task, seed 0:
  - Goal: uniform over the task's goal range (`deployment.config`).
  - Object: the goal plus a Gaussian offset of 30 mm, 30 mm and 30° on yaw and each
    hinge, scaled by U(0, 1).
  - The cube: uniform over its start range (x 0.30–0.35 m, y ±0.10 m, any yaw).
- The goal is fitted on a frame without the object, the object on a frame with both.

**The pixel-center convention.** MuJoCo's pixel k spans [k, k + 1], while OpenCV's (the
calibration's) is centered on k. Rendered without that half pixel, every fit was off by
−0.7 mm in x (1280 × 720) and −2.4 mm (224). With it, the bias is gone, so the renders
here use it. The twins (`pairs._real_camera`) do not (Part 2).

**Cube Lifting's wrist refinement.**
- The real pipeline fits the cube on the 1280 × 720 start still, then shifts it to the
  wrist camera's view (`fit_cubes_in_wrist`): the two calibrations disagree by
  (−5.0, +3.4) mm on average over the 90 real trials.
- Here the start is the external fit displaced by that disagreement. It is refined on
  the wrist frame at home, rendered from the true pose with the wrist camera's
  distortion.
- The refinement's own twins come from the pairs (no distortion, half a pixel off), as
  in the real pipeline.

**Results** (`table_measurement_sim`, `fig_measurement_sim`, `samples_<task>.csv`).
Absolute errors of the accepted fits, mean ± std:

| Task | Object | Image | Accepted | Position (mm) | Yaw (°) | Hinges (°) | Overlap (pp) | Success flips at 90 % |
|---|---|---|---|---|---|---|---|---|
| Cube Lifting | cube | 1280 × 720 | 512/512 | 0.26 ± 0.13 | | | | |
| | cube | 224 crop | 512/512 | 0.84 ± 0.47 | | | | |
| | cube, wrist refined | wrist 224 | 512/512 | 6.14 ± 0.17 → 0.98 ± 0.36 | | | | |
| Push-T | T | 1280 × 720 | 512/512 | 0.33 ± 0.19 | 0.19 ± 0.15 | | 0.42 ± 0.46 | 5/512 |
| | goal marker | 1280 × 720 | 512/512 | 0.32 ± 0.19 | 0.09 ± 0.08 | | | |
| | T | 224 crop | 512/512 | 0.98 ± 0.54 | 0.59 ± 0.48 | | 1.26 ± 1.19 | 10/512 |
| | goal marker | 224 crop | 512/512 | 0.69 ± 0.43 | 0.27 ± 0.21 | | | |
| Chain Pushing | chain | 1280 × 720 | 512/512 | 0.44 ± 0.36 | 0.42 ± 0.42 | 0.94 ± 0.96, 0.82 ± 0.87 | 0.50 ± 0.51 | 4/512 |
| | goal marker | 1280 × 720 | 512/512 | 0.34 ± 0.23 | 0.18 ± 0.16 | 0.41 ± 0.66, 0.37 ± 0.36 | | |
| | chain | 224 crop | 512/512 | 1.57 ± 1.19 | 1.61 ± 1.31 | 3.49 ± 2.87, 3.34 ± 3.02 | 1.51 ± 1.45 | 9/506 |
| | goal marker | 224 crop | 506/512 | 1.06 ± 0.93 | 0.80 ± 0.86 | 2.17 ± 2.52, 1.78 ± 1.89 | | |

- **1280 × 720, where the trial outcomes and goals are measured:** every object and
  goal is within half a millimetre and a fraction of a degree on average, the chain's
  hinges within 1°. Success at 90 % overlap changes in 4–5 of 512 samples.
- **224 crop, the per-frame poses and probe labels:** about three times coarser. One
  pixel covers about 4 mm on the table there, against about 1.4 mm at 1280 × 720.
- **Chain errors:** taken against the better of the chain's two orderings, since a chain
  read from its other end is the same chain. Overlap and flips count the samples with
  both fits accepted.

## Part 2: real images against their twins

The kept pairs of the feature analysis (`artifacts/analysis/<task>/dataset/real.npz`
and `real_sim.npz`: 233, 3,337 and 2,025 pairs) with their twins exactly as the feature
analysis rendered them.

**The twins' known deviations from the real camera**, all of them inside the numbers
below:
- **No lens distortion** (MuJoCo renders a pinhole): 0.12 px on average, 0.72 px at
  most over the workspace in the 224 crop.
- **Half a pixel off in u and v** (the pixel-center convention, Part 1): about 2 mm on
  the table.
- **The T and the chain float 1 mm above the table**: their origin sits at
  `REST_HEIGHT` (13 and 16 mm) for half heights of 12 and 15 mm. The cube rests on the
  table.

**Measures** (`measurement_pairs`, the masks and search of `alignment.py`):
- **Real masks:** the real object from the rig's color segmentation, the real arm
  from the Segment Anything masks (`arm_mask.py`).
- **Twin masks:** the twin's object mask and its whole-robot mask.
- **IoU:** before and after the integer shift (±15 px) that maximizes it.
- **Offsets:** the distance between the masks' centroids, before and after that shift.
- **Conversion to mm** through the real camera's model:
  - the object on the table plane at its mid-height;
  - the arm at the gripper center's depth from the camera (the wrist camera placed by
    the frame's joints for Cube Lifting).
- **Consistency:** the IoUs, shifts and centroid offsets equal the stored
  `features/mechanism/offsets_pairs_<task>.csv.gz` exactly.

**Results** (`table_measurement_pairs`, `fig_measurement_pairs`, `pairs_<task>.csv`),
mean ± std over the pairs:

| Task | Part | Pairs | IoU | IoU, aligned | Offset (px) | Offset (mm) | Best shift (px) | Offset, aligned (px) | Offset, aligned (mm) |
|---|---|---|---|---|---|---|---|---|---|
| Cube Lifting | object | 233 | 0.88 ± 0.04 | 0.89 ± 0.04 | 1.7 ± 1.1 | 1.5 ± 0.9 | 1.4 ± 1.1 | 0.9 ± 0.7 | 0.9 ± 0.6 |
| | arm | 233 | 0.85 ± 0.01 | 0.88 ± 0.01 | 5.0 ± 0.9 | 2.6 ± 0.5 | 4.3 ± 0.6 | 5.1 ± 1.3 | 2.6 ± 0.7 |
| Push-T | object | 3,337 | 0.86 ± 0.03 | 0.91 ± 0.03 | 1.0 ± 0.6 | 3.7 ± 1.8 | 1.1 ± 0.3 | 0.7 ± 0.6 | 2.4 ± 1.9 |
| | arm | 3,337 | 0.80 ± 0.07 | 0.84 ± 0.07 | 3.9 ± 3.0 | 11.1 ± 8.3 | 1.8 ± 0.9 | 3.1 ± 2.7 | 8.9 ± 7.5 |
| Chain Pushing | object | 2,025 | 0.86 ± 0.03 | 0.89 ± 0.03 | 1.1 ± 0.5 | 3.9 ± 1.7 | 1.1 ± 0.4 | 0.7 ± 0.5 | 2.2 ± 1.7 |
| | arm | 2,025 | 0.80 ± 0.08 | 0.83 ± 0.08 | 3.6 ± 2.4 | 10.1 ± 6.5 | 1.5 ± 0.8 | 2.9 ± 2.2 | 8.2 ± 6.0 |

- **Objects:** the real object lies within about one pixel of its twin in every task.
  - In the pushing tasks, the best shift averages (+0.36, +0.90) px in u and v, with the
    same sign in both tasks.
  - A twin rendered half a pixel off needs +0.5 px in u and v, so the half pixel
    accounts for most of it, and about 0.4 px (≈ 1.6 mm) in v remains.
  - In Cube Lifting the cube was refined on these wrist frames, and its shift averages
    (−0.16, +0.05) px.
- **Arm in the external view:** it agrees less (IoU 0.80, about 10 mm at the gripper's
  depth). The offset varies from frame to frame (std 6–8 mm) and survives the best
  shift, so it is mostly a difference in silhouette, not a camera offset. Its sources
  are not separated here: cables the model lacks, the SAM mask's boundary, and the
  joints interpolated to an assumed exposure time (`calibration.md`).
- **Wrist view (Cube Lifting):** the twin's fingers sit 4.1 px too high in every frame
  (std 0.6 px). Shifting the whole robot mask does not reduce the centroid offset, so
  the difference lies in the fingers' shape or opening, not in the camera.

`fig_measurement_overlay` shows the pair closest to each task's mean object IoU: the real
image with the twin's object and gripper outlined.

| Task | Pair | Trial, step | Object IoU (task mean) |
|---|---|---|---|
| Cube Lifting | 205 | goal3/R3MResNet50-AfaFull32/run1, 10 | 0.878 (0.878) |
| Push-T | 579 | goal1/DinoV3ViTS16-AfaFull6/run1, 325 | 0.860 (0.860) |
| Chain Pushing | 1262 | goal2/NatureCnn-FlattenRelu/run5, 5 | 0.859 (0.859) |

## Part 3: the fitting method against AprilTags on real images

This checks the **fitting method** on real images, not the current goal fit on the
hollow outline.

**The images.**
- Three external-camera frames at 1280 × 720 from 2026-09-15 (`c833dab`, removed in
  `41337dd`), when the goal was a filled T of green tape with two AprilTags (tag25h9,
  ids 0 and 1) printed on paper beside its stem.
- The external camera has not moved since; the November recalibration corrected its
  estimate. So the current calibration applies to them.
- `measurement_apriltag` takes them from git into `artifacts/measurement/apriltags/`.

**Tag reference.** As `c833dab:src/vbrl/deployment/goal_pose.py` computed it, through
the current calibration:
- both tag centers onto the table plane;
- the yaw along the baseline from tag 0 to tag 1;
- the origin 4.8 mm + 7 mm (the white margin) back along the stem from the midpoint.

Goal 2's sheets lie swapped. It shows the T the same way up as goal 3 but with the ids
in reverse order, which put its tag pose 180° and 23 mm (twice the stem offset) out;
`c833dab` kept that pose as `goal2_swapped.png`. Its tags are read in swapped order.

**Fit.** `measure_goal`'s method with one change: the segmented region is the filled
tape, not the hole inside an outline. Everything else is the same as `measure_goal`:
- chromaticity mask, workspace window and thresholds;
- the flat T footprint with a free edge offset;
- the 36 yaws and the Nelder–Mead refinement;
- the IoU threshold.

**Plane check.** Each tag's own pose (`solvePnP`, 31 mm black square) lies
7.6–10.1 mm below the calibrated table plane. On the calibrated plane the squares
measure 30.1–30.3 mm instead of 31 mm. Both follow equally from a plane 8.6 mm too
high or from tags printed about 2.5 % small; three images cannot tell them apart. The
comparison is therefore computed twice: on the calibrated plane, and with the plane
lowered by 8.6 mm to where the tags put it. Tag reference and fit use the same plane
each time.

**Results** (`table_measurement_apriltag`):

| Plane | Goal | Position (mm) | Yaw (°) | Fit IoU |
|---|---|---|---|---|
| calibrated | 2 | 0.23 | −0.10 | 0.962 |
| | 3 | 0.46 | −0.03 | 0.957 |
| | 4 | 0.60 | +0.17 | 0.969 |
| | **mean ± std** | **0.43 ± 0.19** | **0.10 ± 0.07** | |
| lowered 8.6 mm | 2 | 0.45 | −0.09 | 0.961 |
| | 3 | 0.49 | −0.15 | 0.955 |
| | 4 | 0.52 | +0.14 | 0.966 |
| | **mean ± std** | **0.49 ± 0.03** | **0.12 ± 0.03** | |

- **Agreement:** the fit and the AprilTags agree to 0.43 ± 0.19 mm and
  0.10 ± 0.07°. That is the goal marker's accuracy on rendered images at the same
  resolution (Part 1: 0.32 ± 0.19 mm, 0.09 ± 0.08°).
- **The plane does not change it.**
- **The tape T's size:** the fitted edge offset is −1.3 to −1.7 mm on the calibrated
  plane and −1.1 to −1.2 mm on the lowered one, so the tape T measures slightly smaller
  than the T on either plane.

## Files

| File | Content |
|---|---|
| `calibration.md` | every step that matches twins and measurement to the rig |
| `samples_<task>.csv` | Part 1 per sample: truth (`true_*`), fit (`fit_*`), IoU, accepted, errors, overlap and flips |
| `table_measurement_sim.{csv,tex}`, `fig_measurement_sim.pdf` | Part 1 summary; the figure shows the position and angle errors per object and image |
| `pairs_<task>.csv` | Part 2 per pair and part: IoU, best shift, offsets in px and mm |
| `table_measurement_pairs.{csv,tex}`, `fig_measurement_pairs.pdf` | Part 2 summary; the figure shows the IoU and the offset in mm per task and part, before and after the best shift |
| `fig_measurement_overlay.{pdf,csv}` | Part 2: the typical pair per task (closest to the mean object IoU) |
| `table_measurement_apriltag.{csv,tex}` | Part 3 per goal and plane, with the tag reference, the fit and the plane check |
