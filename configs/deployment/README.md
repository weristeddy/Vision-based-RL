# Real robot

Trained policies on a Trossen WidowX AI arm with two RealSense D405 cameras, run from a
Jetson AGX Thor. Use `uv run --no-sync`, or `source .venv/bin/activate` once: ONNX Runtime is
installed by `jetson/setup.sh` outside the lockfile, and a plain `uv sync` removes it.

| file | content |
| --- | --- |
| `rig.yaml` | arm IP, cameras (serial, exposure, gain, white balance), control settings |
| `<task>.yaml` | the camera the policies see, episode length, goals, and each policy's W&B run |
| `calibration.json` | camera intrinsics and poses, and the table plane, all written by the calibration script |

Policies are read from `ckpts/deployment/<task>/<policy>.onnx`:

```bash
python -m vbrl.deployment.fetch_policies configs/deployment/push_t.yaml
```

The run IDs in the task files are the thesis policies, fetched from the thesis' W&B project. To
deploy other policies, put their run IDs in the task file and add `--project <entity>/mjlab`.

## Run a policy

```bash
vbrl-deploy configs/deployment/push_t.yaml --policy DinoV2ViTS14-AfaFull6 --goal 2 --max-steps 400 --log artifacts/deployment/dino_1.npz
vbrl-deploy configs/deployment/push_t.yaml --policy NatureCnn-FlattenRelu --goal 2 --dry-run
vbrl-deploy configs/deployment/lift_cube.yaml --policy R3MResNet50-Global --goal 1 --max-steps 400
vbrl-deploy configs/deployment/lift_cube.yaml --policy CompactVit-Svea --goal 0.40,0.10,0.30 --log artifacts/deployment/lift.npz --record-other
vbrl-deploy configs/deployment/push_chain.yaml --policy CompactVit-Svea --max-steps 600
vbrl-deploy configs/deployment/push_t.yaml --home     # hold the start pose; Ctrl-C parks
vbrl-deploy configs/deployment/push_t.yaml --park     # rest pose, torque off
```

- `--goal` is a goal number, a `goal.json`, or the values: `x,y,z` for Lift-Cube, `x,y,yaw` for
  Push-T. Push-Chain policies see the goal only as the tape outline and need none.
- `--dry-run` moves the arm to its start pose and evaluates the policy without sending actions.
- Ctrl-C ends a run; the arm then lifts and parks. 400 steps are 20 s.
- During Lift-Cube runs the arrow keys move the goal by 2 cm (up and down: z, left and right: y);
  `--no-keyboard-goal` turns them off.
- `--record-other` adds the second camera to the `--log` file.
- `--action-gain` and `--action-smoothing` override `rig.yaml`; 1.0 passes the policy through.

The observation order, joint limits, action scale, control rate and ramp are stored in the ONNX
file. A policy whose control rate or ramp differs from `rig.yaml` is refused.

## Evaluate

One goal at a time, every policy from every start, with both cameras recorded:

```bash
python -m vbrl.deployment.collect configs/deployment/push_t.yaml --goal 2
```

For Push-T and Push-Chain the taped goal is measured first, with the object off the table. Success
is a final overlap of at least 0.90, for Lift-Cube a held cube within 5 cm of the goal. Trials go to
`artifacts/real_eval/<task>/goal<n>/<policy>/run<k>/`, with one `results.csv` per task. Finished
trials are skipped, so an interrupted block can be continued.

The same measurement by hand, from an image or directly from the camera:

```bash
vbrl-measure push_t configs/deployment/push_t.yaml --save goal.json --annotate goal_fit.png
vbrl-measure push_t configs/deployment/push_t.yaml --goal goal.json --annotate object_fit.png
```

A fit with an IoU below 0.8 is marked UNRELIABLE.

## Match the camera to the simulation

A policy fails when the camera image is much darker or differently tinted than its training images.
This prints the median brightness, red to green ratio and clipped share of the image the policy
sees, for one or several exposures:

```bash
python -m vbrl.deployment.camera configs/deployment/push_t.yaml --exposures 6500 9000 11500
```

The simulated images have a median of about 140 (mostly 110 to 170) and a ratio of about 1.24
(mostly 1.13 to 1.35). Set the exposure and white balance in `rig.yaml`; a lower white balance
lowers the ratio. Daylight changes within minutes, so repeat this before each goal.

## Calibrate the cameras

```bash
python -m vbrl.rig.calibrate
```

The arm moves by itself, so keep the workspace clear. The script asks for a ChArUco board on the
table (5 × 7 squares of 55 mm, 41 mm markers, 5 mm thick), then for ArUco marker 41 (35 mm) on the
closed gripper, both from `DICT_5X5_50`. It photographs both from 20 poses, solves both
camera poses and the table plane, writes `calibration.json` and prints the two `<camera>` lines
for the robot model `wxai_measured.xml`. `--solve-only` repeats the solution from the saved images.

## Watch a policy in the browser

```bash
vbrl-play Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen \
  --wandb-run-path <entity>/mjlab/<run> --goal 0.38442 0.01567 0.0124 --num-envs 4
```

The viewer listens on port 8080. From another computer, forward it with
`ssh -L 8080:localhost:8080 <user>@<jetson>`.
