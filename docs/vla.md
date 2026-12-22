# SmolVLA and π0.5

These policies have no image crop, so ReView warps the full 84 px frame before the
policy's own preprocessing. The policy and the simulator run in separate environments:
`--sim-python` names the interpreter with robomimic or ManiSkill installed, and the
evaluator starts it as a local subprocess.

| | Environment | State | Models |
| --- | --- | --- | --- |
| SmolVLA | LeRobot 0.6.1, Python 3.12 | nine-dimensional | one per robomimic task; one for the three ManiSkill tasks |
| π0.5 | [openpi](https://github.com/Physical-Intelligence/openpi) at `650c5b0` | nine-dimensional | one per simulator, three tasks each |

Install this package with `pip install -e . --no-deps` in each environment. The simulator
environments are described in [robomimic.md](robomimic.md) and [maniskill.md](maniskill.md),
which also cover the demonstration files used below.

## SmolVLA

```bash
python -m review.vla.convert --policy smolvla --simulator robomimic --root data/vla/can_smolvla \
    --repo-id local/can_smolvla --sources can=data/robomimic/can/ph/image.hdf5
python -m review.vla.smolvla --base SMOLVLA_BASE_DIR --output weights/smolvla_base_review
bash scripts/train_smolvla.sh weights/smolvla_base_review data/vla/can_smolvla local/can_smolvla runs/smolvla_can
```

`SMOLVLA_BASE_DIR` is a local copy of `lerobot/smolvla_base`. The second command changes
only its declared inputs and outputs. Training runs the action expert for 100,000 updates
in FP32 on one GPU. For ManiSkill, pass all three sources to one `convert` command.

```bash
python -m review.vla.evaluate --policy smolvla --simulator robomimic --task can \
    --checkpoint runs/smolvla_can/checkpoints/100000/pretrained_model \
    --lerobot-dataset data/vla/can_smolvla --demos data/robomimic/can/ph/image.hdf5 \
    --sim-python ROBOMIMIC_PYTHON --level L2 --camera-seed 15 --output outputs/smolvla_can_L2_c15
```

## π0.5

Run these in the openpi environment. Training used eight GPUs at batch size 256.

```bash
python -m review.vla.convert --policy pi05 --simulator maniskill --repo-id local/maniskill_pi05 \
    --sources pull=data/maniskill/pull/cache.h5 push=data/maniskill/push/cache.h5 \
              roll_ball=data/maniskill/roll_ball/cache.h5
python -m review.vla.pi05 norm  maniskill --openpi OPENPI_DIR
python -m review.vla.pi05 train maniskill --openpi OPENPI_DIR --exp-name review
python -m review.vla.evaluate --policy pi05 --simulator maniskill --task push \
    --checkpoint CHECKPOINT_STEP_DIR --demos data/maniskill/push/cache.h5 \
    --sim-python MANISKILL_PYTHON --level L2 --camera-seed 15 --output outputs/pi05_push_L2_c15
```

Training takes 20,000 updates on ManiSkill and 6,500 on robomimic.

## Protocol

Levels L0--L3, camera seeds 15--19; 25 episodes per camera on robomimic (seeds from 93000)
and 50 on ManiSkill (seed 70500). On robomimic, the paper reused the four reset images
stored by the Diffusion Policy runs; pass such a tensor with `--target target4.pt`. By
default the evaluator collects its own. `--level nominal` evaluates the nominal camera.
ActMAD is implemented for SmolVLA only.
