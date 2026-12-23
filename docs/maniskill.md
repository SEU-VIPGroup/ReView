# ManiSkill: Diffusion Policy and ACT

## Environment

Python 3.10 with `pip install -r requirements-maniskill.txt`, then `pip install -e .`.
Simulation and rendering need an NVIDIA GPU with Vulkan support.

## Tasks

The three tasks in `review/maniskill/envs/` use `fixed=True` and a rebuilt table scene.
We use `PushCubeRand-v1` and `RollBallRand-v1` from the
[ManiSkill revision used by CamPoseOpensource](https://github.com/ripl/ManiSkill/tree/a0e4a9edc03a1d47c3bcd44b5bc90d66669815b8/mani_skill/envs/tasks/tabletop).
Our `PullCubeRand-v1` combines the PullCube task with the table and cameras from
PushCubeRand. PushCube also requires the cube to stay on the table. These changes
limit direct comparisons with the official ManiSkill3 tasks.

The camera has a one-radian field of view. Frames are rendered at 252 px and box-filtered
to 84 px; without this anti-aliasing, half-pixel shifts alone reduce PushCube success.

## Data

Download `trajectory.h5` and `trajectory.json` together for each task and keep them in
the same directory. The trajectories use `pd_ee_delta_pose` actions and include the
environment states needed for rendering. The links below point to the original data
from [CamPoseOpensource](https://github.com/ripl/CamPoseOpensource/blob/e0647105a0f3946581d253c55dc9fd1218fa0974/setup.sh).
We verified both files for each linked task against the inputs used in our experiments.

| Task | Episodes | Demonstrations |
| --- | ---: | --- |
| PushCube | 550 | [push_rand](https://drive.google.com/drive/folders/1UFrmxnU4fADCeUlEY2jnls3XH85JV6Xh) |
| RollBall | 568 | [roll_rand](https://drive.google.com/drive/folders/1eXiqU_WJxKzS3LtbR5TaF2_lzxSGlcgo) |
| PullCube | 249 | Separate trajectories, not included in this release |

For PushCube, save both files in `demos/push_rand/` and run

```bash
python -m review.maniskill.data --task push --demos demos/push_rand/trajectory.h5 --output data/maniskill/push
```

This replays the stored states and writes `cache.h5` and `cache.json` with a fixed 90/10
trajectory split.

## Training

```bash
python -m review.maniskill.train --policy dp  --cache data/maniskill/push/cache.h5 --output runs/push_dp
python -m review.maniskill.train --policy act --cache data/maniskill/push/cache.h5 --output runs/push_act
```

Both policies receive RGB only. Use 30,000 updates, except RollBall Diffusion Policy with
`--steps 200000`. Choose the checkpoint by nominal-camera success:

```bash
python -m review.maniskill.evaluate --task push --checkpoint runs/push_dp/best_val.pt \
    --level nominal --output outputs/push_nominal
```

## Evaluation

```bash
python -m review.maniskill.evaluate --task push --checkpoint runs/push_dp/best_val.pt \
    --cache data/maniskill/push/cache.h5 --level L2 --camera-seed 15 \
    --methods no_adapt review review-pix ecc oracle actmad --output outputs/push_L2_c15
```

One command evaluates one camera. The paper uses levels L0--L3, camera seeds 15--19 and
50 parallel episodes (seed 70500): 20 cameras and 1,000 episodes per task and method. All
methods share the 16 demonstration frames, four reset images (seeds 62001--62004) and
initial states.

| Method | Meaning |
| --- | --- |
| `no_adapt` | nominal center crop |
| `review` | the policy's own early features |
| `review-pix` | grayscale correlation |
| `review-imagenet` | ImageNet ResNet-18 features |
| `rgb`, `pooled` | controls: coarse RGB matching; features without spatial layout |
| `ecc`, `sift` | classical homography registration |
| `oracle` | table-plane homography from the true camera poses |
| `actmad`, `adabn` | network adaptation; AdaBN needs BatchNorm (ACT) |

`--identity-check` keeps the unwarped input when the fit is within calibration noise. It
costs 20 additional fits per method.
