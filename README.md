# Give the Policy Its View Back: Recovering Frozen Visuomotor Policies from Camera Drift

**ICLR 2027** · **arXiv: coming soon**

This repository contains the code for ReView, a test-time calibration method for manipulation policies whose camera has moved. ReView fits a six-parameter image warp from 16 demonstration frames and four reset images taken with the moved camera, then applies it to every incoming frame while the policy stays frozen. Over six robomimic and ManiSkill tasks, it raises average success by 28 points for Diffusion Policy, 22 for ACT, 24 for SmolVLA and 16 for π0.5.

![The camera is bumped, and ReView warps the drifted image back to the view the policy was trained on.](docs/media/teaser.png)

## Installation

ReView needs Python 3.10 or later, PyTorch 2 and NumPy.

```bash
git clone https://github.com/SEU-VIPGroup/ReView.git
cd ReView
pip install -e '.[test]'
python -m pytest -q
```

The simulators and VLA libraries have conflicting dependencies, so each one gets its own environment. The guides under [Experiments](#experiments) list the versions we used.

## Usage

### Fit a warp

Save 16 initial demonstration frames and four reset images from the moved camera as `torch` tensors, and export the early layers of your policy's visual encoder with TorchScript. Then run:

```bash
python -m review.cli \
  --source source16.pt --target target4.pt --encoder features.ts \
  --sensor-focal 2.414 --device cuda:0 --output outputs/warp.pt
```

`--sensor-focal` is `1 / tan(fov / 2)` for the vertical field of view of your camera; 2.414 corresponds to 45°. Tensor shapes and the remaining options are described in [docs/method_api.md](docs/method_api.md).

### Run the policy

Load the warp once and use it in place of the policy's center crop:

```python
from review import load_warp, correct_images

warp, binding, mode = load_warp("outputs/warp.pt", device="cuda:0")
images = correct_images(images, warp, binding, mode)
```

[docs/integration.md](docs/integration.md) shows how to call the fitting code from Python, attach it to a robomimic policy, and handle policies without a crop, such as SmolVLA.

The warp cannot recover parts of the scene that have left the image, so success drops as the camera moves further. Look at a few corrected images before running the policy on a real robot.

## Experiments

### robomimic

This command downloads the Can demonstrations, trains Diffusion Policy on GPU 0, and evaluates it under all four drift levels. `lift` and `square` work the same way.

```bash
pip install -r requirements-robomimic.txt
bash scripts/reproduce_dp.sh can 0 outputs/can
```

To evaluate an existing checkpoint with one camera:

```bash
python -m review.robomimic.benchmark \
  --task can --checkpoint CHECKPOINT.pth --dataset data/robomimic/can/ph/image.hdf5 \
  --level L2 --camera-seed 15 --output outputs/can_L2_c15
```

Level L2 moves the camera by 5–7 cm and rotates it by 5–7°. See [docs/robomimic.md](docs/robomimic.md) for the other levels, the baselines and ACT.

### ManiSkill

[docs/maniskill.md](docs/maniskill.md) covers Diffusion Policy and ACT on PullCube, PushCube and RollBall. The [data guide](docs/maniskill.md#data) links to the PushCube and RollBall demonstrations. The PullCube demonstrations are not included.

### SmolVLA and π0.5

[docs/vla.md](docs/vla.md) covers data conversion, fine-tuning and evaluation on both simulators. For SmolVLA on ManiSkill, matching ImageNet ResNet-18 features (`--methods review-imagenet`) works better than matching the policy's own features.

## Results

Success rate (%) averaged over six tasks and drift levels L0–L3:

| | Diffusion Policy | ACT | SmolVLA | π0.5 |
| --- | ---: | ---: | ---: | ---: |
| Original camera | 86.0 | 84.5 | 70.8 | 70.0 |
| Moved camera | 34.2 | 50.9 | 20.2 | 45.2 |
| Moved camera + ReView | 62.3 | 73.1 | 44.4 | 61.6 |

`python results/tables.py` prints the per-task tables from the success counts of each camera in `results/`. [docs/reproducibility.md](docs/reproducibility.md) lists what we compared between this code and the original runs.

## Citation

```bibtex
@inproceedings{zhuang2027review,
  title     = {Give the Policy Its View Back: Recovering Frozen Visuomotor Policies from Camera Drift},
  author    = {Zhuang, Qiyuan and Dai, Meipo and Shuai, Ying-Jie and Xu, He-Yang and Wang, Yijun and Wei, Xiu-Shen},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). Some files are adapted from ManiSkill, CamPoseOpensource and DETR; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
