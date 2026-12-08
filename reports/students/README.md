# Students: final evaluation and learning curves (first view)

Push-T and Lift-Cube, six encoders, three seeds each; Push-T also R3M layer 3 + AFA
and DINOv3 + AFA. Push-Chain (image goal) is in training; its figures follow.

| encoder | Push-T runs (seeds 1000, 2000, 3000) | Lift-Cube runs | Push-Chain image-goal runs |
| --- | --- | --- | --- |
| DINOv2 + AFA | `ohkztpwp`, `q34wcoo7`, `omkgrm7i` | `oaq4s80l`, `qm999vka`, `buljwnnl` | `nnlg9thd`, `k0bi70sg`, `s4exluhh` |
| DINOv3 + AFA | `3as2xhht`, `m2pto71o`, `w9xo68gg` | not trained | `0gew65go`, `jg2fdyag`, `8ofxzw3a` |
| DINOv2 global | `1fmoiz87`, `2e07q98c`, `686bg8dm` | `lxecudf0`, `v3zwmalb`, `q274r4ra` | `cgmiyp18`, `gq498ktj`, `lk36zl5a` |
| R3M + AFA | `d4upzxez`, `a3tkw1b4`, `8hrb42a7` | `94dlia0s`, `zyiyjmnb`, `vqm70h53` | queued |
| R3M global | `r7zhk0cc`, `1sn561i7`, `uvygjxty` | `csfdx04e`, `4md02xdm`, `himcw4vq` | `16lq4wlq`, `v2bormsh` training |
| R3M layer 3 + AFA | `rloss30v`, `8hmnpvna`, `3m0j2d3x` | not trained | queued |
| Nature CNN | `lvvsamd6`, `pg149st9`, `jxmgv168` | `vwr1mvaf`, `5o1prtxa`, `rumte7b7` | `byw0dfrh`, `60spbso4`, `3xg3elq8` |
| CompactViT | `9ndoybcd`, `ka06fn9o`, `859y417j` | `xzshwd6v`, `qhqnoijf`, `swff3q1s` | `u0p1f09n`, `aua6w0l0`, `jvgxj1g9` |

DINOv3 runs before commit `75f2baa` (`5t6nx3qk`, `gbq6yqkg`, `fs8ruz1w`; global:
`gbl6ao1n`, `ilt0hk04`, `ueg86l0f`) saw 224 px instead of DINOv3's native 256 px and are
left out of every figure; DINOv3 global was not retrained.

Teachers: Push-T `auxcyfuo`, Lift-Cube `u6bm8899`, Push-Chain `yxkvn60y`. Students:
DAgger distillation, 8,000 (Push-T), 3,000 (Lift-Cube) and 15,000 (Push-Chain)
iterations, 1,024 envs × 4 ranks, all trained on `real_texture_wood`. The Push-Chain
students see the goal only as the marker in the image.

## Push-Chain image goal, first results

In distribution (`wood049`, 512 episodes, final checkpoint), mean ± std over seeds, in
%, both on the whole chain's footprint at the last step: success, overlap ≥ 0.90 (W&B
`chain_final_success`); overlap (`chain_overlap`). The other scenes are in each run's
W&B summary (`final/<scene>/<metric>`).

| encoder | seeds | success | overlap |
| --- | --- | --- | --- |
| CompactViT | 3 | 67.3 ± 3.9 | 89.0 ± 0.4 |
| Nature CNN | 3 | 66.9 ± 4.8 | 88.6 ± 0.5 |
| DINOv3 + AFA | 3 | 26.4 ± 1.8 | 81.6 ± 0.4 |
| DINOv2 + AFA | 3 | 25.8 ± 1.0 | 81.8 ± 0.1 |
| DINOv2 global | 3 | 0.0 | 22.9 ± 0.2 |
| R3M global | 1 of 3 | 0.0 | 16.0 |
| R3M + AFA, R3M layer 3 + AFA | queued | | |

## Evaluation protocol

Final checkpoint, 512 episodes per scene, mean action, seed 0. Every scene is `wood049`
with one factor changed; everything else (light, camera pose, object and goal color
within the rig's range, friction) is randomized as in training and drawn from the same
seed, so the 512 episodes are identical across scenes.

| scene | change against `wood049` |
| --- | --- |
| In distribution (`wood049`) | a training wood texture near the bank's median |
| Rig table (`real_table`) | the rig's own tabletop photo (unseen, wood) |
| Marble table (`marble019`) | unseen material, brightness matched to training |
| Light color (`ood_light`) | table light fixed to RGB (0.08, 0.40, 0.45), Colosseum-style |
| Color swap (`colour_swap`) | Push-T: object green, goal bordeaux (each the other's training median). Lift-Cube: the goal is never in view, so only the cube turns green; labeled "Object green" there |
| Object color sweep (`object_color_sweep`) | object over a 256-color chart (15 hues x 16 shades + 16 grays), 2 episodes per color |
| Goal color sweep (`goal_color_sweep`, Push-T) | goal over the same chart |

## Files

- `final_evaluation_runs.csv`: one row per run, scene and metric (`task, encoder, run,
  seed, scene, metric, value`).
- `final_evaluation_summary.csv`: per task, encoder, scene and metric over the three
  seeds (`seeds, mean, std, min, max`). Filter `metric == success` for the LaTeX table.
- `<task>_overview.{pdf,png}`: success per encoder and scene, mean ± std (heatmap).
- `<task>_scenes.{pdf,png}`: the same per scene, with every seed shown.
- `<task>_learning_curves.{pdf,png}`: per-checkpoint evaluation over training, mean
  over seeds with the min-max range shaded, teacher's final value dashed.
  `*_curves.csv` and `*_final.csv` hold the numbers.

## Captions

The figures carry no titles; these go into `\caption{}`.

- `pusht_overview`: *Push-T, success rate (%) of the distilled students per evaluation
  scene, mean ± standard deviation over three seeds (512 episodes each). Every scene
  is the in-distribution table with one factor changed.*
- `pusht_overview_overlap`: *Push-T, final overlap with the goal (%) at the last step of
  the episode, mean ± standard deviation over three seeds, same scenes as the success
  rate.*
- `liftcube_overview`: *Lift-Cube, success rate (%) per evaluation scene, mean ± standard
  deviation over three seeds: the cube held within 5 cm of the goal at the end of the
  episode. The goal is outside the wrist camera's view, so the color swap only turns
  the cube green.*
- `<task>_scenes`: *Success rate per evaluation scene and encoder: mean (large marker),
  individual seeds (small markers) and their range (line).*
- `pusht_learning_curves`: *Push-T, success rate and final overlap over distillation,
  evaluated every 100 iterations in the training scene; line, mean over three seeds;
  band, range across seeds; dashed, the teacher's final value.*
- `pushchain_learning_curves`: *Push-Chain (image goal), final success rate and final
  overlap of the whole chain over distillation, evaluated every 100 iterations in the
  training scene; line, mean over seeds; band, range across seeds; dashed, the
  teacher's final value.* Preliminary: R3M + AFA has two seeds, R3M layer 3 + AFA one.
- `liftcube_learning_curves`: *Lift-Cube, success rate and final position error of the
  cube over distillation; line, mean over three seeds; band, range across seeds; dashed,
  the teacher's final value.*

## Caption notes

- Success: Push-T, overlap with the goal ≥ 0.90 reached during the episode. Lift-Cube,
  as on the real robot (`held_at_goal`): at the last step the gripper is closing and
  blocked by the cube, and its TCP is within 5 cm of the goal. MJLab's own success
  (the cube within 5 cm at any step) stays in the CSVs as `success`; it counts a cube
  carried to the goal and dropped, which separates the encoders in the green-cube
  scene (R3M + AFA 70 % against 12 % held). Final overlap and position error at the
  last step.
- The learning curves evaluate every 100th checkpoint in the training scene
  (`real_texture_wood`, randomized table), the overview in the fixed scenes, so the
  final points differ slightly.
- Push-T DINOv2 + AFA (all seeds) and DINOv2 global (seeds 1000, 2000) were trained and
  their curves evaluated with the goal tape 2.4 mm proud; all other runs and every
  final scene evaluation use the flat tape (0.2 mm). Re-evaluated under the flat tape,
  DINOv2 + AFA gained 3-8 points.
- Lift-Cube success saturates for every encoder in distribution; the position error
  separates them there.

## DINOv2 against DINOv3

Both with AFA, three seeds, success in % (mean ± std; Push-T as in the overview).

| Push-T | DINOv2 + AFA | DINOv3 + AFA (256 px) |
| --- | --- | --- |
| Training scene (learning curve, final checkpoint) | 75.7 ± 6.5 | 79.4 ± 2.7 |
| `wood049` | 82.7 ± 5.2 | 78.5 ± 2.7 |
| `real_table` | 82.1 ± 0.4 | 69.7 ± 4.2 |
| `marble019` | 81.4 ± 6.8 | 72.4 ± 2.1 |
| `ood_light` | 85.4 ± 4.7 | 81.1 ± 3.5 |
| `colour_swap` | 11.0 ± 2.8 | 18.6 ± 0.5 |
| Object color sweep | 32.8 ± 6.1 | 34.5 ± 1.4 |
| Goal color sweep | 38.8 ± 12.4 | 51.8 ± 2.6 |

At its native 256 px DINOv3 matches DINOv2 in the training scene and on the
in-distribution table, falls behind on the unseen tables (most on the rig's own,
−12 points) and holds up better under color changes.

## Regenerate

```bash
uv run python -m vbrl.analysis.final_evaluation --output reports/students

uv run python -m vbrl.analysis.learning_curves --project eduard-nicolae-robot-learning/mjlab \
  --curve "DINOv2 + AFA=ohkztpwp,q34wcoo7,omkgrm7i" --curve "DINOv3 + AFA=3as2xhht,m2pto71o,w9xo68gg" \
  --curve "DINOv2 global=1fmoiz87,2e07q98c,686bg8dm" \
  --curve "R3M + AFA=d4upzxez,a3tkw1b4,8hrb42a7" --curve "R3M global=r7zhk0cc,1sn561i7,uvygjxty" \
  --curve "R3M layer 3 + AFA=rloss30v,8hmnpvna,3m0j2d3x" \
  --curve "Nature CNN=lvvsamd6,pg149st9,jxmgv168" --curve "CompactViT=9ndoybcd,ka06fn9o,859y417j" \
  --reference "Teacher=auxcyfuo" --metric success --metric overlap \
  --name pusht_learning_curves --output reports/students

uv run python -m vbrl.analysis.learning_curves --project eduard-nicolae-robot-learning/mjlab \
  --curve "DINOv2 + AFA=nnlg9thd,k0bi70sg,s4exluhh" --curve "DINOv3 + AFA=0gew65go,jg2fdyag,8ofxzw3a" \
  --curve "DINOv2 global=cgmiyp18,gq498ktj,lk36zl5a" \
  --curve "R3M + AFA=sstg5fcv,qndt13px" --curve "R3M global=16lq4wlq,v2bormsh,fbsgdn2m" \
  --curve "R3M layer 3 + AFA=26forgzi" \
  --curve "Nature CNN=byw0dfrh,60spbso4,3xg3elq8" --curve "CompactViT=u0p1f09n,aua6w0l0,jvgxj1g9" \
  --reference "Teacher=yxkvn60y" --metric chain_final_success --metric chain_overlap \
  --name pushchain_learning_curves --output reports/students

uv run python -m vbrl.analysis.learning_curves --project eduard-nicolae-robot-learning/mjlab \
  --curve "DINOv2 + AFA=oaq4s80l,qm999vka,buljwnnl" --curve "DINOv2 global=lxecudf0,v3zwmalb,q274r4ra" \
  --curve "R3M + AFA=94dlia0s,zyiyjmnb,vqm70h53" --curve "R3M global=csfdx04e,4md02xdm,himcw4vq" \
  --curve "Nature CNN=vwr1mvaf,5o1prtxa,rumte7b7" --curve "CompactViT=xzshwd6v,qhqnoijf,swff3q1s" \
  --reference "Teacher=u6bm8899" --metric success --metric position_error --ylim position_error=0,40 \
  --name liftcube_learning_curves --output reports/students
```

The encoder colors are fixed in `vbrl.analysis.final_evaluation.ENCODERS`; the learning
curves look them up by curve name, so the `--curve` order only sets the legend order.
