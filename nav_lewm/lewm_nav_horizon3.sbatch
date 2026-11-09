#!/bin/bash
# Three-frame-ahead diagnostic for the navigation action ablation.
# Usage: sbatch nav_lewm/lewm_nav_horizon3.sbatch continuous 3072
#        sbatch nav_lewm/lewm_nav_horizon3.sbatch no_action 3072
#
# This preserves the seven-scene split, model, loss, seed protocol, and
# 500-update budget from the completed one-step experiment.  It changes only
# num_preds from 1 to 3, so the target is three frames after the first context
# position.  The first stage compares A0 with A2; A1 is deferred until action
# information is demonstrably useful at this longer offset.
#SBATCH --job-name=lewm-nav-h3
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-h3-%j.out

set -euo pipefail

condition="${1:?pass continuous or no_action}"
seed="${2:?pass integer seed}"
case "$seed" in
  ''|*[!0-9]*)
    echo "seed must be a non-negative integer" >&2
    exit 2
    ;;
esac
case "$condition" in
  continuous)
    data_name="nav_continuous"
    data_source="continuous"
    ;;
  no_action)
    data_name="nav_no_action"
    data_source="continuous"
    ;;
  *)
    echo "unknown condition: $condition (use continuous or no_action)" >&2
    exit 2
    ;;
esac

repo=/scratch/xf810/nav/le-wm-nav-action
data_root=/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5
train_data="$data_root/nav_${data_source}_train.h5"
val_data="$data_root/nav_${data_source}_val.h5"

if [ ! -f "$train_data" ] || [ ! -f "$val_data" ]; then
  echo "Expected validated formal HDF5 files are missing." >&2
  exit 2
fi

export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"

/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$train_data" \
  "data.validation_dataset.name=$val_data" \
  output_model_name="lewm_vlnce7_h3_${condition}_s${seed}" \
  subdir="vlnce7_h3_${condition}_s${seed}_${SLURM_JOB_ID}" \
  seed="$seed" \
  num_preds=3 \
  trainer.max_epochs=10 \
  +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches=50 \
  +trainer.limit_val_batches=10 \
  loader.batch_size=32 \
  loader.num_workers=6 \
  loader.persistent_workers=true \
  loader.prefetch_factor=2 \
  loader.pin_memory=true
