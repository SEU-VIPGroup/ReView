#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo 'Usage: bash scripts/reproduce_dp.sh TASK PHYSICAL_GPU NEW_OUTPUT_DIRECTORY' >&2
  exit 2
fi
task_name=$1
render_gpu=$2
run_output=$3
case "$task_name" in lift|can|square) ;; *) echo 'TASK must be lift, can or square' >&2; exit 2;; esac
[[ "$render_gpu" =~ ^[0-9]+$ ]] || { echo 'PHYSICAL_GPU must be a nonnegative integer' >&2; exit 2; }
task_python=${REVIEW_PYTHON:-python}
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"
if [[ -e "$run_output" ]]; then
  echo 'Output directory already exists; choose a new directory.' >&2
  exit 2
fi
mkdir -p -- "$run_output"
export CUDA_VISIBLE_DEVICES="$render_gpu"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="$render_gpu"
dataset_dir="data/robomimic/$task_name/ph"
if [[ ! -f "$dataset_dir/image.hdf5" ]]; then
  if [[ ! -f "$dataset_dir/low_dim_v15.hdf5" ]]; then
    "$task_python" -m review.robomimic.data download --tasks "$task_name" --root data/robomimic
  fi
  "$task_python" -m review.robomimic.data render --dataset "$dataset_dir/low_dim_v15.hdf5"
fi
"$task_python" -m review.robomimic.data inspect --dataset "$dataset_dir/image.hdf5" --task "$task_name"
"$task_python" -m review.robomimic.train --config "configs/robomimic/dp_$task_name.json" \
  --dataset "$dataset_dir/image.hdf5" --output "$run_output/training" --name dp --device cuda:0
checkpoint=$("$task_python" -m review.robomimic.select_checkpoint --run "$run_output/training/dp")
"$task_python" -m review.robomimic.matrix --task "$task_name" --checkpoint "$checkpoint" \
  --dataset "$dataset_dir/image.hdf5" --device cuda:0 --render-device "$render_gpu" \
  --output "$run_output/evaluation" --execute
"$task_python" -m review.robomimic.summarize --root "$run_output/evaluation" --output "$run_output/summary.csv"
