#!/usr/bin/env bash
# Fine-tune SmolVLA's action expert (frozen vision-language backbone, FP32, 100,000 updates).
# Run in the LeRobot environment. robomimic uses one model per task; ManiSkill co-trains one
# model on its three tasks. The dataset comes from `python -m review.vla.convert`.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'Usage: bash scripts/train_smolvla.sh BASE_CHECKPOINT LEROBOT_DATASET_DIR REPO_ID OUTPUT_DIR' >&2
  exit 2
fi
lerobot-train \
  --policy.path="$1" --policy.device=cuda --policy.use_amp=false \
  --policy.scheduler_warmup_steps=1000 --policy.scheduler_decay_steps=100000 \
  --policy.scheduler_decay_lr=0.0000025 \
  --dataset.root="$2" --dataset.repo_id="$3" \
  --batch_size=64 --num_workers=4 --steps=100000 --save_freq=20000 \
  --env_eval_freq=0 --log_freq=100 --seed=1000 \
  --output_dir="$4" --wandb.enable=false
