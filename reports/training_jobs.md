# Training jobs

One row per submitted Slurm job; fill in the job ID right after `sbatch` prints it.
Every student job runs 3 seeds (1000, 2000, 3000) one after another on 4 B200.

| job ID | submitted | task IDs | label | iterations | status |
| --- | --- | --- | --- | --- | --- |
| 3498729 | 2026-11-26 | `Mjlab-PushT-WoodTable-DinoV3ViTS16-AfaFull6-Trossen` | `distill-auxcyfuo-dinov3-256` | 8,000 | done: `3as2xhht`, `m2pto71o`, `w9xo68gg` |
| 3498733 | 2026-11-26 | `Mjlab-PushChain3-WoodTableImageGoal-DinoV3ViTS16-AfaFull6-Trossen` | `distill-yxkvn60y-imagegoal-dinov3-256` | 15,000 | done: `0gew65go`, `jg2fdyag`, `8ofxzw3a` |
| 3541326 | 2026-11-27 | `Mjlab-PushChain3-WoodTableImageGoal-NatureCnn-FlattenRelu-Trossen`, `…-CompactVit-Svea-Trossen` | `distill-yxkvn60y-imagegoal` | 15,000 | done: Nature CNN `byw0dfrh`, `60spbso4`, `3xg3elq8`; CompactViT `u0p1f09n`, `aua6w0l0`, `jvgxj1g9` |
| 3589404 | 2026-11-27 | `Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-Global-Trossen` | `distill-yxkvn60y-imagegoal` | 15,000 | done: `cgmiyp18`, `gq498ktj`, `lk36zl5a` |
| 3589405 | 2026-11-27 | `Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-Global-Trossen` | `distill-yxkvn60y-imagegoal` | 15,000 | running: `16lq4wlq` done, `v2bormsh` |
| 3589406 | 2026-11-27 | `Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50-AfaFull32-Trossen` | `distill-yxkvn60y-imagegoal` | 15,000 | queued |
| 3589407 | 2026-11-27 | `Mjlab-PushChain3-WoodTableImageGoal-R3MResNet50L3-AfaFull16-Trossen` | `distill-yxkvn60y-imagegoal` | 15,000 | queued |

Done before: `Mjlab-PushChain3-WoodTableImageGoal-DinoV2ViTS14-AfaFull6-Trossen`,
label `distill-yxkvn60y-imagegoal`, runs `nnlg9thd`, `k0bi70sg`, `s4exluhh`.
