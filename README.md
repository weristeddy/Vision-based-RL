# Vision-Based RL

![Cube Lifting, Push-T and Chain Pushing in simulation and on the real robot](docs/tasks.webp)

*Trained policies in simulation (top) and on the real robot (bottom), 2× speed. The real
Cube Lifting and Push-T trials succeed. Chain Pushing remains unsolved on the real robot:
the clip ends at the best overlap reached, 70 %. [Full-resolution video](docs/tasks.mp4).*

Visual encoders for sim-to-real manipulation on a Trossen WidowX AI arm, built on
[MJLab](https://github.com/mujocolab/mjlab). Three tasks of increasing visual demand
(Lift-Cube, Push-T, Push-Chain). Students trained from scratch (Nature CNN, compact
ViT) or on frozen DINOv2, DINOv3 and R3M, with a global readout or AFA, are
distilled from one state teacher per task.

**The task ID is the contract.** `Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen`
fixes task, robot, scene, camera, encoder, adapter, network and training recipe.
Seed, env count, iterations, video and logging are flags.

## Install

```bash
uv sync                       # .venv from uv.lock
uv run vbrl-fetch-backbones   # once: DINOv2, DINOv3, R3M into .models/
uv run pytest -m "not sim" -q # ~1 min, no simulator
```

Run every command with `uv run`, or `source .venv/bin/activate` once.

Training logs to [Weights & Biases](https://wandb.ai). Log in once per machine with an API key from
<https://wandb.ai/authorize>:

```bash
wandb login                                   # workstation
apptainer exec rl.sif wandb login             # cluster, after building the image
```

Runs, evaluations, checkpoints and ONNX files then go to the project `mjlab` of the account that is
logged in. In `<entity>/mjlab/<run>` below, the entity is that account and the run is the ID in the
run's URL. `--agent.wandb-project <name>` selects another project, `export WANDB_USERNAME=<team>`
a team, and `--agent.logger tensorboard` trains without an account.

## Tasks

| task | teacher | students | camera |
| --- | --- | --- | --- |
| Lift-Cube | `Mjlab-LiftCube-State-Trossen`, 1,500 it. | `Mjlab-LiftCube-WoodTable-<Arch>-Trossen`, 3,000 it. | wrist |
| Push-T | `Mjlab-PushT-State-Trossen`, 8,000 it. | `Mjlab-PushT-WoodTable-<Arch>-Trossen`, 8,000 it. | external |
| Push-Chain | `Mjlab-PushChain3-State-Trossen`, 20,000 it. | `Mjlab-PushChain3-WoodTable-<Arch>-Trossen`, 15,000 it. | external |

`<Arch>` is one of `NatureCnn-FlattenRelu`, `CompactVit-Svea`,
`DinoV2ViTS14-{Global,AfaFull6}`, `R3MResNet50-{Global,AfaFull32}`; Push-T adds
`DinoV3ViTS16-{Global,AfaFull6}` and `R3MResNet50L3-AfaFull16`. `vbrl-list` prints
every registered ID. `<Task>-WoodTableE2E-NatureCnn-FlattenRelu` trains the same policy with
PPO from images instead of distilling it.

The Push-T and Push-Chain teachers start episodes at home, beside or above the object, drawn from a
[start bank](src/vbrl/tasks/utils/near_object_start.py) inspired by AlphaNIST.

## Scenes

| scene | tabletop | role |
| --- | --- | --- |
| `real_texture_wood` | 153 wood textures | training |
| `real_texture` | 768 AmbientCG textures | training, wider randomization |
| `wood049` | one training wood | evaluation, in distribution |
| `real_table` | photo of the real tabletop | evaluation |
| `marble019` | marble | evaluation |
| `ood_light` | as `wood049`, teal light | evaluation |
| `colour_swap` | as `wood049`, object and goal colors swapped | evaluation |
| `object_color_sweep`, `goal_color_sweep` | as `wood049`, 256 colors | evaluation |

`vbrl-evaluate <TASK_ID> --wandb-run-path <run>` runs a policy in every evaluation scene of its
task.

## Local

```bash
vbrl-list                                            # task IDs, architectures, scenes
vbrl-play Mjlab-PushT-State-Trossen --agent random   # Viser viewer, no checkpoint

# A short teacher run, then a student distilled from it.
vbrl-train Mjlab-PushT-State-Trossen --env.scene.num-envs 512 --agent.max-iterations 50
vbrl-train Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen --env.scene.num-envs 64 \
  --agent.resume True --wandb-run-path <entity>/mjlab/<teacher run>

# Watch or record a trained policy.
vbrl-play <TASK_ID> --agent trained --wandb-run-path <entity>/mjlab/<run>
vbrl-play <TASK_ID> --agent trained --checkpoint-file <model.pt> --record artifacts/run.mp4
```

A student learns from any teacher of its task. For a teacher that was not logged to W&B, replace
`--wandb-run-path` with `--agent.experiment-name push_t_state --agent.load-run <run folder>`.

The viewer opens at <http://localhost:8080>. `--record` writes an `.mp4` or a looping `.gif`
instead; `--num-envs` shows several environments side by side, `--scene` picks the tabletop
and, for Push-T, `--goal 0.38 0.02 0.01` fixes the goal pose (x, y, yaw).

After training, `vbrl-train` evaluates every saved checkpoint (training curve,
`eval/*`), evaluates the final one in all evaluation scenes (`final/*`, color sweeps
as tables), deletes the intermediate checkpoints and uploads the final checkpoint
and its ONNX to W&B. `--evaluate False` skips this. The same evaluation by hand:

```bash
vbrl-evaluate <TASK_ID> --wandb-run-path <entity>/mjlab/<run> --log   # final scenes into the run
vbrl-evaluate <TASK_ID> --run-dir logs/rsl_rl/<experiment>/<run>      # curve and final scenes
vbrl-evaluate <TASK_ID> --checkpoint <model.pt> --scenes wood049 marble019
```

## Cluster (Slurm)

Everything runs inside the pinned Apptainer image; the cluster has no Python on the
host. Build it once, and again after a dependency change:

```bash
apptainer build --force rl.sif rl.def
```

`cluster/submit.sh --profile {a100,b200,testing,a100-single,b200-single}` passes
everything after `--` to `vbrl-train`. Four-GPU profiles run 1,024 envs per rank
unless `--env.scene.num-envs` says otherwise.

```bash
# Teacher, three seeds one after another in one job.
bash cluster/submit.sh --profile b200 --seeds 3 -- \
  Mjlab-PushT-State-Trossen --env.scene.num-envs 8192 --label pusht-teacher

# Students of several architectures, three seeds each, from the best teacher seed.
bash cluster/submit.sh --profile b200 --seeds 3 -- \
  Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen,Mjlab-PushT-WoodTable-DinoV2ViTS14-Global-Trossen \
  --agent.resume True --wandb-run-path <entity>/mjlab/<teacher run> --label distill-<teacher run>

# Push-Chain with its own iteration count.
bash cluster/submit.sh --profile b200 --seeds 3 -- \
  Mjlab-PushChain3-State-Trossen --env.scene.num-envs 8192 \
  --agent.max-iterations 20000 --label pushchain3-teacher

# One job per architecture of a variant.
bash cluster/submit_sweep.sh --variant WoodTable --arch PushT --dry-run \
  -- --agent.resume True --wandb-run-path <entity>/mjlab/<teacher run>

# A viewer, or any command inside the image.
bash cluster/view.sh --profile testing -- Mjlab-PushT-State-Trossen --agent random
apptainer exec --nv --env "PYTHONPATH=$PWD/src" rl.sif <command>
```

Pull new code on the cluster only while none of your jobs runs: a job reads the
checkout, and its evaluation imports modules after training.

## Real robot

```bash
uv sync --extra deploy        # hardware drivers
bash jetson/setup.sh          # Jetson AGX Thor only: CUDA preload, ONNX Runtime, GPU check
```

One file per task in [`configs/deployment/`](configs/deployment/) ([details](configs/deployment/README.md))
lists its camera, its policies (the best seed of each) and its goals; `rig.yaml`
holds the arm, both cameras and the control settings. Every tool reads the task file:

```bash
python -m vbrl.deployment.fetch_policies configs/deployment/push_t.yaml       # ckpts/deployment/push_t/
vbrl-deploy configs/deployment/push_t.yaml --policy R3MResNet50L3-AfaFull16 --goal 2
vbrl-deploy configs/deployment/lift_cube.yaml --policy NatureCnn-FlattenRelu --goal 1 --dry-run
vbrl-deploy configs/deployment/lift_cube.yaml --home                           # hold home and stop
python -m vbrl.deployment.collect configs/deployment/push_t.yaml --goal 2     # evaluation block
```

Object and goal poses from an external-camera frame, the same fit for every task.
The goal is measured once from a frame without the object:

```bash
vbrl-measure push_t goal_frame.png --save goal.json
vbrl-measure push_t end_frame.png --goal goal.json        # pose and overlap
vbrl-measure push_chain frame.png --links 3 --goal goal.json
vbrl-measure lift_cube frame.png
```

## Feature analysis

Three scripts, one question each. All take a dataset folder and any number of
`<TASK_ID> <W&B run or model.pt>` pairs, and write a CSV and a plot.

```bash
# How well can the object pose be read from the features with a linear model?
python -m vbrl.analysis.linear_probe --data artifacts/datasets/push_t --policies \
  Mjlab-PushT-WoodTable-DinoV2ViTS14-AfaFull6-Trossen <entity>/mjlab/<run> \
  Mjlab-PushT-WoodTable-CompactVit-Svea-Trossen <entity>/mjlab/<run>

# How far apart are the features of a real image and its simulated twin?
python -m vbrl.analysis.feature_distance --data artifacts/datasets/push_t --policies <TASK_ID> <run>

# Which pixels does the action depend on (HiResCAM), and are they on the gripper, object and goal?
python -m vbrl.analysis.hirescam --data artifacts/datasets/push_t --policies <TASK_ID> <run>
```

A dataset folder holds two files. `N` real images each have a simulated twin that shows
the same state:

| file | arrays |
| --- | --- |
| `pairs.npz` | `real`, `sim` (N × 3 × 224 × 224, uint8), `mask` (N × 224 × 224, bool: gripper, object and goal), `actor` (the policy's vector observation), `trial`, `step`, `object` |
| `train.npz` | `images` (M × 3 × 224 × 224, uint8), `episode`, `object` |

`object` is a structured array with the pose to read out, in meters and radians: `x, y, yaw`
for Push-T, `x, y, z` in the gripper frame for Lift-Cube, `x, y, yaw, hinge_1, hinge_2` for
Push-Chain. `--target` selects another pose array of the same form, such as Push-Chain's
`goal`; rows with NaN are skipped. The thesis results are in
[`reports/results/features/`](reports/results/features/).

## Extend

**An encoder** is one file and two table rows. The file loads the backbone and returns a
feature map, a global feature, or both:

```python
# src/vbrl/vision/backbones/dino.py
from transformers import AutoModel

from .preprocessing import imagenet_normalize, to_feature_map


def load():
  return AutoModel.from_pretrained("facebook/dino-vits16", add_pooling_layer=False)


def spatial_features(backbone, images):
  tokens = backbone(imagenet_normalize(images)).last_hidden_state
  return to_feature_map(tokens[:, 1:], (14, 14))


def global_features(backbone, images):
  return backbone(imagenet_normalize(images)).last_hidden_state[:, 0]
```

```python
# src/vbrl/vision/registry.py: a row in ENCODERS and one in ARCHITECTURES
"dino_vits16": EncoderSpec(
  dino.load,
  channels=384,
  grid=14,
  spatial_features=dino.spatial_features,
  global_features=dino.global_features,
),

"DinoViTS16-Afa": ("dino_vits16", "afa"),
```

One line in `tasks/push_t/config/trossen/__init__.py` then registers the student:

```python
_student("Mjlab-PushT-WoodTable-DinoViTS16-Afa-Trossen", "DinoViTS16-Afa")
```

It trains, evaluates, plays and exports like every other ID. `frozen=False` in the encoder row
trains the backbone as well.

**A task** is one folder in [`tasks/`](src/vbrl/tasks/) with an env cfg, its `mdp/` terms and a
`config/<robot>/` that registers its IDs. Tasks share code only through `tasks/utils/` and
never import each other.

**A scene** is one row in [`scenes/presets.py`](src/vbrl/scenes/presets.py).

## Layout

```
src/vbrl/
├── scripts/      the command-line tools
├── tasks/        lift_cube/, push_t/, push_chain/, and utils/ with what they share
├── vision/       encoders and adapters, combined in registry.py
├── scenes/       tables, lights and colors for training and evaluation
├── training/     PPO, distillation, and the runner that exports ONNX
├── evaluation/   rollouts, checkpoint evaluation, video recording
├── analysis/     linear probe, feature distance, action saliency
├── deployment/   real-robot loop, policy, arm, cameras, data collection
├── rig/          camera calibration, object and goal measurement
└── asset_zoo/    robot, objects, textures
configs/deployment/   the rig, its camera calibration, one file per task
reports/              thesis results as CSV
```

## Tests

```bash
uv run pytest -m "not sim"   # no simulator
uv run pytest                # adds the tests that build and step a simulator (GPU)
```
