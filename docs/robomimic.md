# robomimic: Diffusion Policy and ACT

This workflow starts from the public proficient-human demonstrations, trains a policy,
selects a checkpoint with nominal-camera rollouts, and evaluates the frozen policy after
camera displacement. Sections 1--7 cover Diffusion Policy (DP); section 8 covers ACT.

## 1. Environment

Use Python 3.10 and a CUDA-capable GPU for training and evaluation. Install a matching
PyTorch/torchvision pair for your system, then from the project root:

```bash
python -m pip install -r requirements-robomimic.txt
python -m pip install -e '.[test]'
python -m pytest -q
```

The integration targets robomimic 0.5.0, robosuite 1.5.1 and MuJoCo 3.9.0.
The development environment uses PyTorch 2.12.0 and torchvision 0.27.0. The dependency file
also pins the older Diffusers/Hugging Face versions required by robomimic 0.5.0; do not
independently upgrade them while reproducing this configuration.

For Linux headless rendering on physical GPU 0:

```bash
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
```

Use `--device cuda:0` for the first GPU visible to PyTorch. Set `--render-device` and
`MUJOCO_EGL_DEVICE_ID` to the physical GPU used by EGL. The dataset-rendering and rollout
commands require an NVIDIA driver with EGL support. The included renderer lifecycle
scope manages CameraMover's simulation/context reloads; it does not modify installed
packages. The optional robomimic private-macro warning requires no setup script.

## 2. Download and render demonstrations

```bash
python -m review.robomimic.data download --tasks lift can square --root data/robomimic

python -m review.robomimic.data render \
  --dataset data/robomimic/lift/ph/low_dim_v15.hdf5
python -m review.robomimic.data render \
  --dataset data/robomimic/can/ph/low_dim_v15.hdf5
python -m review.robomimic.data render \
  --dataset data/robomimic/square/ph/low_dim_v15.hdf5

python -m review.robomimic.data inspect \
  --dataset data/robomimic/lift/ph/image.hdf5 --task lift
```

Downloads use robomimic's official dataset registry. Rendering replays stored states under
robosuite 1.5.1 and writes `image.hdf5` next to each input dataset. It renders agentview
and wrist RGB at 84x84, with `done_mode=0`, matching the original dataset preparation.
The DP uses agentview only. Existing output datasets are never overwritten by the wrapper.
Keep both downloaded states and rendered images; rendering all trajectories can take a
substantial amount of time and disk space.

For a quick rendering check, use `--n 1 --output-name image_check.hdf5`. Do not use that
single-demonstration file for the full training command, which expects 200 demonstrations.
Use `download --dry-run` to inspect public download destinations without transferring files.

## 3. Train DP

First check the data/optimizer interface with two batches:

```bash
python -m review.robomimic.train \
  --config configs/robomimic/dp_lift.json \
  --dataset data/robomimic/lift/ph/image.hdf5 \
  --output outputs/training --name lift_smoke --device cuda:0 --smoke
```

Then launch full training with a new run name:

```bash
python -m review.robomimic.train \
  --config configs/robomimic/dp_lift.json \
  --dataset data/robomimic/lift/ph/image.hdf5 \
  --output outputs/training --name lift_dp --device cuda:0
```

Use `dp_can.json` / `can/ph/image.hdf5` / `can_dp`, or
`dp_square.json` / `square/ph/image.hdf5` / `square_dp`, for the other tasks.
`--dry-run` prints the resolved configuration without importing the training backend.
The wrapper calls robomimic's training function directly, so training errors return a
nonzero exit status. No training algorithm is reimplemented in the wrapper.

The task JSON files retain the original training settings, with portable data/output
paths and video saving disabled. Each epoch has 100 optimizer updates. Maximum training
budgets are 150 epochs for Lift, 250 for Can, and 600 for Square. These are training
budgets, not assertions that the last epoch is the best checkpoint. Checkpoints are
evaluated every 50 epochs on 50 nominal-camera rollouts with a 400-step horizon.

The policy is a GroupNorm ResNet18 with spatial softmax and a conditional 1D U-Net.
It observes two frames, predicts 16 actions, and executes eight. RGB uses random 76x76
crops during training and center crops for inference. The DDPM has 100 training and
inference steps, a cosine noise schedule, and epsilon prediction. AdamW uses batch size
64, learning rate 1e-4, weight decay 1e-6, 500 warmup updates, cosine decay and EMA.
The proprioceptive observation is end-effector position/quaternion plus gripper state.

## 4. Select by nominal-camera success

```bash
python -m review.robomimic.select_checkpoint --run outputs/training/lift_dp
```

This prints the checkpoint with the highest nominal rollout success encoded in the
robomimic training filename, breaking ties by earlier epoch. Use this path below. Do not
select a checkpoint based on its camera-drift results. The evaluator loads its EMA
weights, including the EMA encoder used by ReView.

## 5. One camera condition

```bash
python -m review.robomimic.benchmark \
  --task lift --checkpoint PATH_TO_SELECTED_CHECKPOINT.pth \
  --dataset data/robomimic/lift/ph/image.hdf5 \
  --level L2 --camera-seed 15 --device cuda:0 --render-device 0 \
  --output outputs/evaluation/lift/L2/camera_15
```

The command performs the complete adaptation/evaluation sequence:

1. Select initial RGB frames from 16 demonstrations using seed 4242 and the numeric-sorted
   HDF5 training mask. Validation-mask episodes are excluded from the reference set.
2. Apply one independently sampled camera displacement; collect four reset RGB frames
   with reset seeds 62001--62004 and no actions.
3. Fit ReView and ReView-pix from the same references, with 200 steps per restart,
   identity plus the two best translation starts, and fixed frozen policy weights.
4. Evaluate No adaptation, ReView and ReView-pix on the same 25 initializations, with a
   300-step horizon and evaluation seed base 70100.
5. Check equality of initial physical-state/image hashes and policy-noise seeds across
   methods. Check the realized camera displacement against its requested magnitude.

Policy training uses all 200 demonstrations because its HDF5 filter is unset. The
training-mask restriction in step 1 applies specifically to reference selection.

The severity bands are L0 [0,3), L1 [3,5), L2 [5,7) and L3 [7,10), plus L4 [10,14) and
L5 [14,18) for the larger-drift appendix. Translation
magnitudes are in centimeters and rotation magnitudes are in degrees, with independent
uniform draws. Directions are normalized 3D Gaussian draws. The streams are
`101 * camera_seed + 7` for directions/translation and `101 * camera_seed + 29` for
rotation magnitude. Camera displacements are fixed throughout a condition.

ReView is inserted at the EMA encoder's CropRandomizer input, sampling the full84 sensor
to a corrected crop76. It does not warp wrist RGB, change proprioception, or modify
diffusion inference. A rejected geometry uses the unadapted policy and stays in the
evaluation denominator.

`--methods` selects other methods: `review-imagenet`, `rgb`, `pooled`, `ecc`, `sift`,
`oracle` (support-plane homography from the true camera poses) and `actmad`. AdaBN needs
BatchNorm, so it applies to ACT only. `--identity-check` keeps the unwarped input when the
fit is within calibration noise.

For a short execution check using the same fitting budget:

```bash
python -m review.robomimic.benchmark \
  --task lift --checkpoint PATH_TO_SELECTED_CHECKPOINT.pth \
  --dataset data/robomimic/lift/ph/image.hdf5 \
  --level L2 --camera-seed 15 --episodes 1 --horizon 8 \
  --device cuda:0 --render-device 0 --output outputs/rollout_smoke
```

This verifies the pipeline, not success rates. For nominal evaluation, use `--level clean`
and `--methods no_adapt`; clean uses the same camera-mover reset path at zero displacement.

## 6. Full evaluation matrix

```bash
python -m review.robomimic.matrix \
  --task lift --checkpoint PATH_TO_SELECTED_CHECKPOINT.pth \
  --dataset data/robomimic/lift/ph/image.hdf5 \
  --device cuda:0 --render-device 0 --output outputs/main --execute
```

Repeat for Can and Square with their selected checkpoints. Default evaluation is four
levels x five cameras (seeds 15--19) x 25 initializations per task, giving 1,500 episodes
per method across three tasks. The matrix launcher runs conditions sequentially in
separate processes. Omit `--execute` to print the plan. Use `--resume` to skip completed
conditions after checking their checkpoint/protocol metadata. Incomplete conditions are
preserved; rerun them under a new output root rather than overwriting their evidence.

## 7. Inspect and summarize your runs

Each camera directory contains:

| File | Purpose |
| --- | --- |
| `run.json` | Protocol, checkpoint hash, completion status and aggregate success |
| `source16.pt`, `target4.pt` | RGB images actually used for calibration |
| `references.json` | Demonstration IDs, reset seeds and realized camera geometry |
| `review.pt`, `review-pix.pt` | Fitted six-parameter warps |
| `calibration.json` | Final fitting objective, validity and fallback decisions |
| `episodes.json` | Per-episode success, initial-state/image hashes, action hashes |

```bash
python -m review.robomimic.summarize --root outputs/main --output outputs/summary.csv
```

The summarizer checks paired resets and complete per-condition episodes. It reports
per-task/per-level success averaged over cameras, sample standard deviation over cameras,
and paired improvement over No adaptation. When all four levels are present, an `all` row
first averages levels within each camera and then summarizes the camera averages.
It marks whether all five default cameras
are present and rejects duplicate conditions or mixed checkpoints/horizons within a task.

## 8. ACT

```bash
python -m review.robomimic.act train --task can --dataset data/robomimic/can/ph/image.hdf5 \
  --output runs/act_can
python -m review.robomimic.act evaluate --task can --dataset data/robomimic/can/ph/image.hdf5 \
  --checkpoint runs/act_can/CHECKPOINT.pt --level nominal --output outputs/act_can_nominal
python -m review.robomimic.act evaluate --task can --dataset data/robomimic/can/ph/image.hdf5 \
  --checkpoint runs/act_can/CHECKPOINT.pt --level L2 --camera-seed 110 \
  --methods no_adapt actmad oracle review-pix review --output outputs/act_can_L2_c110
```

ACT trains on the 180 demonstrations of `mask/train` and receives one RGB frame with the
end-effector pose and gripper joints. Its camera seeds are 110--114, not 15--19. The paper
uses 25 episodes per camera.

## Upstream references

- [robomimic Diffusion Policy training](https://robomimic.github.io/docs/tutorials/training_diffusion_policy.html)
- [robomimic public datasets](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)
- [Rendering observations from states](https://robomimic.github.io/docs/datasets/robosuite.html)
- [robomimic installation](https://robomimic.github.io/docs/introduction/installation.html)

Third-party packages and datasets retain their own licenses.
