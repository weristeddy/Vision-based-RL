# How the rendered twins are matched to the real images

Every step that makes a simulated twin show the same scene as a real frame, and
every step of the real pose measurement. Status at `a6a111a` (2026-12-16).

Where a step applies:

- **Fit**: the real measurement (`rig/measure.py`, through `ExternalView`), which gives
  the real-trial outcomes (`deployment/collect.py`), the per-frame poses
  (`analysis/real_fits.py`) and the probe labels.
- **Twins**: the rendered pairs (`analysis/pairs.py` with `rig=True`, `analysis/dataset.py`).
- **Training**: the simulated training scenes.

Steps marked ⚠ are applied in one place but not in another.

## Geometry and camera

| Step | Corrects | Current value | File | Introduced | Fit | Twins | Training |
|---|---|---|---|---|---|---|---|
| Camera intrinsics (ChArUco) | focal length, principal point, lens distortion of both D405s | external 424 × 240: fx 219.02, fy 218.47, cx 209.36, cy 123.12; 1280 × 720: fx 657.05, fy 655.41, cx 632.09, cy 369.35; distortion k1 −0.053, k2 0.057, p1 −0.0001, p2 −0.0005, k3 −0.019. Wrist 424 × 240: fx 217.67, fy 217.51, cx 208.04, cy 120.43 | `artifacts/deployment/intrinsics/intrinsics.json` | `a246261` (2026-09-09) | yes, with distortion | focal length and principal point (`pairs._real_camera`); ⚠ **no distortion** (MuJoCo renders a pinhole) | ⚠ focal length only, as a symmetric `fovy` (54.284°, 54.489°); principal point centered, no distortion |
| 224 crop | the policy's center crop of the 424 × 240 stream | crop offset (100, 8) px | `deployment/camera.py`, `ExternalView.cropped`, `pairs.real_intrinsics` | `e44fd88` | yes | yes | n/a (renders 224 × 224) |
| Pixel-center convention | MuJoCo's pixel k spans [k, k + 1], OpenCV's (the calibration's) is centered on k | ⚠ the twins set the principal point without the half pixel: every twin is shifted by 0.5 px in u and v against its real image (about 2 mm on the table at 224, 0.7 mm at 1280 × 720). Found by the rendered benchmark: without the half pixel every fit was off by −0.7 mm (1280 × 720) and −2.4 mm (224) in x | `pairs._real_camera` (twins); `analysis/measurement_benchmark.py` (`_lens_camera`, corrected there) | `5ceafca` | n/a (OpenCV throughout) | ⚠ half a pixel off | n/a (no principal point) |
| External camera pose (eye-to-hand, AprilTag 41 in the gripper) | camera position and orientation in the arm's base frame | pos (0.796063, −0.012552, 0.481251) m, quat (0.657483, 0.255036, 0.244963, 0.665331); RMS 1.19 px; moved 22.5 mm, 1.84° from the earlier calibration | `wxai_measured.xml` (`external_cam`), `artifacts/deployment/extrinsics/extrinsics.json` | `ff9fde9` (2026-11-11) | yes (read from the XML) | yes | yes, plus pose DR ±25 mm, ±0.03 rad and FOV ±2° (off in the twins) |
| Wrist camera pose (hand-eye on the 5 × 7 ChArUco board) | wrist camera on `link_6` | pos (0.055494, 0.012849, 0.053735) m, quat (0.581214, 0.401772, −0.412852, −0.574737); RMS 2.24 px; moved 5.0 mm, 1.1° | `wxai_measured.xml` (`cam`), `extrinsics.json` | `ff9fde9` | n/a (the fit uses the external camera) | yes (Cube Lifting) | yes, plus pose DR ±5 mm |
| Table plane | table height and tilt in the arm's frame | z = c + a x + b y with c −5.211 mm, a 0.038442, b 0.005534 (2.2° rise along x); RMS 0.042 mm | `extrinsics.json` (`table_plane`) | `ff9fde9` | yes (`ExternalView.table`, `on_table`) | yes: table, object and marker on the plane (`pairs._on_table`, `_tilt`, `on_rig_table`), since `5ceafca` | ⚠ no: flat table at −5.0 mm (`TABLE_Z_BASE_M`) |
| Measured robot model | link geometry, joint offsets, camera mounts | `wxai_measured.xml` (follower arm differs only in palm mass) | `asset_zoo/robots/trossen_wxai/` | `2c3eb6d` (2026-10-02); the only model since `98de6ae` | arm kinematics for the gripper position (`deployment/kinematics.py`) | yes | yes |
| Object models | the silhouette the fit renders | collision geoms of the object XML, each a prism from the table to its top (T 24 mm, chain 30 mm, cube 40 mm) | `rig/measure.py` (`parts`), `asset_zoo/objects/` | `e44fd88` | yes | the same XML, rendered | the same XML |
| Object rest height | object on the table | cube: center 20 mm above the plane (rests); ⚠ T: origin 13 mm (`REST_HEIGHT`) for a 12 mm half height, **1 mm above the plane**; chain: 16 mm for 15 mm, **1 mm above** | `tasks/push_t/geometry.py`, `tasks/push_chain/geometry.py`, `pairs._set_t`, `_set_chain` | `5ceafca` | prism from the plane (at rest) | ⚠ T and chain float 1 mm | dropped from `REST_HEIGHT`, settles under physics |
| Goal tape flat | the marker's height | box sunk so 0.2 mm stands above the table (`GOAL_TOP_M`) | `tasks/push_t/goal_marker.py` | `ec99694` (2026-11-15) | tape modeled at 0 mm (the old benchmark saw −0.1 mm in x from this) | yes | yes |

## Timing

| Step | Corrects | Current value | File | Introduced | Fit | Twins | Training |
|---|---|---|---|---|---|---|---|
| Joint positions at the image's exposure | joints are read after the image is taken | shot time = read time − (camera age + exposure / 2); read time = logged time − compute time. Camera age = host time − RealSense frame stamp (global time domain), mean 17–18 ms; compute ~5 ms; exposure per episode from `episode.json` (6.5–11.5 ms; default 8 ms). Joints linearly interpolated to the shot time. No other fixed latency offset | `analysis/pairs.py` (`frame_joints`, `_exposure_ms`), `deployment/loop.py`, `deployment/camera.py` | logging `e44fd88`; interpolation and exposure `5ceafca` | n/a (objects are static on the stills) | yes | n/a; the sim models the command delay separately (`MEASURED_DELAY_LAG`) |

Assumption, not measured: the RealSense frame stamp (global time domain) marks the end
of the exposure, so the image is taken half an exposure before it. If the stamp marks
the start of the exposure or of the readout instead, the joints are read at a time off
by at most one exposure, 6.5–11.5 ms.

## Cube Lifting: the cube on the wrist frames

| Step | Corrects | Current value | File | Introduced | Fit | Twins | Training |
|---|---|---|---|---|---|---|---|
| Wrist refinement | the external and wrist calibrations disagree on the cube | per trial, the cube's x, y shifted on a grid (2 mm over ±10 mm, then 1 mm over ±2 mm) to the best mean IoU of the red pixels on its wrist frames before the 3 cm cut. Mean shift (−5.0, +3.4) mm, length 6.7 ± 1.9 mm over 90 trials | `analysis/dataset.py` (`fit_cubes_in_wrist`), stored in `reports/results/features/pairs_lift_cube.csv` (`cube_fit_dx_mm`, `cube_fit_dy_mm`) | `5ceafca` | the start fit (`start_external.png`) plus the shift, in `control._lift_start` and `real_fits.lift_frames`; the real success uses the robot's TCP, not the cube | yes | n/a |

## Color and exposure

| Step | Corrects | Current value | File | Introduced | Fit | Twins | Training |
|---|---|---|---|---|---|---|---|
| Object and marker color ranges | object and goal colors as measured on the rig | object RGB (0.14–0.36, 0.04–0.11, 0.00–0.03); goal (0.085–0.16, 0.115–0.21, 0.035–0.07) | `scenes/presets.py` (`REAL_TABLE_OBJECT_COLOUR_RANGE`, `REAL_TABLE_GOAL_COLOUR_RANGE`) | object `7b7dd7e` (2026-09-21), goal `ce4f185` / `9da0268` | no: the fit segments by chromaticity relative to the table (margin 0.04) | yes, randomized in the range | yes |
| Fixed exposure and white balance | camera brightness and color matched to training renders | per goal in `episode.json`: Push-T 6500 µs / 5000 K (gain 27); Chain Pushing 9000–11500 µs / 3880–3950 K; wrist 10600 µs / 3830 K (gain 38) | `configs/deployment/rig.yaml`, `episode.json` | `9376cf0` (2026-11-27), `c56e95c` | indirectly (segmentation thresholds) | n/a | n/a |
| Camera color filter | test only: chain recordings mapped to Push-T's camera colors | gains R 0.93, G 0.80, B 0.65 | `analysis/camera_filter.py` | `616e3dd` | no | no | no |
| Color match | test only: albedo candidates rendered against real colors | saturation × (1.0–0.3), value × (0.6–2.2) | `analysis/color_match.py` | `fa63d3b` | no | no | no |

## Segmentation and search (the fit itself)

Red: green chromaticity G/(R+G+B) 0.04 below the table's median inside the
workspace window (x 0.05–0.65 m, y ±0.35 m), R+G+B > 20, largest region. Goal: the
largest region 0.04 above the median, minus the tape (its hole). Search: a grid of
yaws (36; the cube 9 over 90°) and, for the chain, 7 × 7 hinges, centered on the mask;
Nelder–Mead from the three best candidates (steps 10 then 2 mm); goal with the tape
offset as a free parameter. Accepted at IoU ≥ 0.8.

## Changes since the earlier benchmarks

The Push-T benchmark (`abac611`, 2026-11-13) and the Chain Pushing benchmark
(`1813306`, 2026-11-17) ran the code of `deployment/push_t/silhouette.py`, which
`e44fd88` (2026-11-26) replaced with `rig/measure.py`:

- **Object models**: read from the object XML's collision geoms for every task (the
  T was built from `FOOTPRINT_PARTS`); the cube added with a 90° yaw period.
- **Search**: Push-T now refines the three best of the 36 yaws, not only the best.
- **Workspace window**: one for every task (x 0.05–0.65 m, y ±0.35 m); Push-T's was
  x 0.10–0.60 m, y ±0.30 m.
- **Thresholds**: unchanged (chromaticity 0.04, intensity 20, IoU 0.8).
- **Chain overlap**: `633847b` (2026-12-08) replaced the minimum over links
  (`LinkOverlap`) with `ChainOverlap`, the definition the stored results use.
- **The old Push-T benchmark fitted with a view without distortion and with a flat
  table** (`push_t_measurement.py`: `ExternalView(matrix, np.zeros(5), rig.pose, …)`),
  matching its pinhole renders. It did not test the distortion model or the tilted
  plane that the real fits use.

## Reproduction check

With `a6a111a`, the fits reproduce the stored results exactly. Every difference is
0 mm, 0°, 0 IoU and 0 pp:

- Cube Lifting: 20 trials, the start fit plus the stored wrist shift, against the
  objects in `real.npz`.
- Push-T and Chain Pushing, 20 per-frame fits each (224 crops), against
  `real_frames_<task>.csv.gz`.
- 20 end stills each (1280 × 720), pose and overlap, against `results.csv`.
- Every goal (`goal.json`).

The trials were recorded at `9376cf0` (Push-T, Cube Lifting) and `672abee` (Chain
Pushing, part of Cube Lifting); the measurement code did not change between them and
`a6a111a` except the chain overlap, which the stored values already follow.

## Open points

1. ⚠ **Lens distortion.** The fit undistorts with the D405 model; the twins and the
   training renders are pinhole images. Over the workspace the difference is 0.12 px
   on average (max 0.72 px) in the 224 crop (≈ 4.2 mm/px) and 0.36 px (max 2.15 px) at
   1280 × 720 (≈ 1.4 mm/px), about 0.5 mm on the table on average and up to 3 mm at the
   workspace's edges.
2. ⚠ **T and chain 1 mm above the table in the twins** (`REST_HEIGHT` against the half
   height); at the camera's 45° tilt the old chain benchmark saw 1 mm of float as a
   1 mm x bias.
3. ⚠ **Training has no table tilt, no principal-point offset and no distortion**;
   the twins have the first two.
4. ⚠ **The twins are half a pixel off** (pixel-center convention, above).
5. The RealSense frame stamp is assumed to mark the end of the exposure (timing,
   above); not measured.
6. The AprilTag images (`c833dab`, 2026-09-15) show the goal as a filled T of tape,
   not the current hollow outline, with the tags printed on paper beside its stem.
   The external camera has not moved since; the November recalibration corrected its
   estimate. The current goal fit finds no hole in them; the check fits the filled
   T with the same method instead (README, Part 3).
