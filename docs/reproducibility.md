# Stored results and reproducibility

`results/cells.csv` holds the success counts behind the simulation tables: one row per
simulator, policy, method, task, drift level and camera. `results/nominal.csv` holds the
nominal-camera counts. `python results/tables.py --check` recomputes the main table, the
matching-signal table and the feature comparison and compares them with the paper.

Nominal success uses 100 trials for Diffusion Policy, ACT and SmolVLA. For π0.5 it uses 25
trials per robomimic task and 50 per ManiSkill task, so those entries are less precise.

## Camera seeds

A camera is defined by a level and a seed (`review/drift.py`). Seeds are 15--19, except
for ACT on robomimic, which uses 110--114. Methods are always paired on the same cameras
and initial states within a policy. Across those two groups, cameras differ.

## SIFT on ManiSkill

For the Diffusion Policy curves in Figure 5, we evaluated SIFT with RANSAC at
L0–L3 using the same 16 demonstration frames and four reset images per camera
as ECC. On PullCube and PushCube, all 40 fits had fewer than eight mutual
matches. We reused the paired no-adaptation outcomes for these cameras.
On RollBall, all 20 fits passed and we evaluated the fitted warps over 50 trials
per camera. The 60 `maniskill,DP,sift` rows in `results/cells.csv` include both
outcomes. The original and released fitters agree on all 60 decisions and all
20 accepted homographies.

## What was re-checked for this release

The experiments were run with research scripts; this repository is a cleaned-up version.
Before release, the calibration and evaluation code was compared with the stored runs:

| Policy and condition | Compared | Result |
| --- | --- | --- |
| DP, robomimic Can, L2, camera 15 | no adaptation, ReView, ReView-pix, oracle; 4 episodes each | same outcomes; episode lengths equal, except ReView within one step |
| ACT, robomimic Can, L2, camera 110 | no adaptation, ActMAD, oracle, ReView, ReView-pix; 10 episodes each | all 50 outcomes equal |
| SmolVLA, robomimic Lift, L2, camera 15 | ActMAD, oracle, ReView, ReView-pix; 4 episodes each | all 16 outcomes equal |
| DP, ACT, SmolVLA and π0.5, ManiSkill PushCube, L2, camera 15 | four to seven methods; 50 episodes each | counts within three episodes of the stored ones |
| ECC and SIFT, robomimic DP | all 60 camera conditions | identical homographies |
| Support-plane oracle, robomimic | all 60 camera conditions | equal within 2e-6 px |
| ManiSkill rendering, robomimic-to-LeRobot conversion | 7 trajectories; 200 sampled frames | identical data |

Fitted ReView and ReView-pix warps agreed with the stored ones to within 0.04 px, and
ImageNet-feature warps to within 0.1 px; repeated GPU fits differ by similar amounts. Not
compared with stored runs: AdaBN, π0.5 on robomimic, and the other tasks and cameras.

Training was not rerun with the released scripts. They keep the original settings, but
retrained policies will differ from ours.

## Nondeterminism

ManiSkill's GPU simulation is not bitwise deterministic here: with an identical fitted
warp, individual episodes can change outcome. Expect differences of a few episodes per
50-episode cell. Compare methods over all cameras rather than in one cell.

When `robomimic` is imported it loads a CLIP text model from the Hugging Face cache. After
the first download, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` avoids network access.
