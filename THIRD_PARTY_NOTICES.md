# Third-party notices

The files below derive from other projects and keep their licenses. Each file names its
origin in its header.

| Files | Origin | License |
| --- | --- | --- |
| `review/maniskill/envs/*.py` | [ManiSkill3](https://github.com/haosulab/ManiSkill), modified in [CamPoseOpensource](https://github.com/ripl/CamPoseOpensource) | Apache-2.0; modifications MIT, Copyright (c) 2025 RIPL |
| `review/policies/plain_conv.py`, `review/policies/conditional_unet1d.py` | ManiSkill3 Diffusion Policy baseline | Apache-2.0 |
| `review/policies/detr_transformer.py` | [DETR](https://github.com/facebookresearch/detr), Copyright (c) Facebook, Inc. and its affiliates, through CamPoseOpensource | Apache-2.0; modifications MIT, Copyright (c) 2025 RIPL |

Changes made here: imports were adapted to this package, unused code was removed, and the
task registrations override copies already installed with ManiSkill. The Apache License 2.0
is reproduced in `LICENSES/Apache-2.0.txt`. The MIT terms are those in `LICENSE`, with the
copyright line given above.

The baselines in `review/baselines/` are independent implementations of published methods:
ActMAD (Mirza et al., 2023), AdaBN (Li et al., 2018), ECC (Evangelidis and Psarakis, 2008,
through OpenCV) and SIFT with RANSAC (through OpenCV). Simulators, policy libraries,
pretrained weights and demonstrations are installed separately under their own licenses.
