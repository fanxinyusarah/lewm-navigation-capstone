#!/bin/bash
# End-to-end validation for the NavDP-style action-chunk protocol.
# Usage: sbatch nav_lewm/lewm_nav_frameskip5_smoke.sbatch continuous
#        sbatch nav_lewm/lewm_nav_frameskip5_smoke.sbatch no_action
#
# Four sampled images are t, t+5, t+10, t+15.  For each source image, the
# dataset keeps the five primitive navigation actions that advance to the next
# sampled image and flattens them into a 15-D continuous waypoint chunk.  With
# num_preds=1, the LeWM target aligns with exactly that action chunk.
#
# This is a configuration smoke test only, not a reported result.
#SBATCH --job-name=lewm-nav-f5-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-f5-smoke-%j.out

set -euo pipefail

condition="${1:?pass continuous or no_action}"
case "$condition" in
  continuous)
    data_name="nav_continuous"
    ;;
  no_action)
    data_name="nav_no_action"
    ;;
  *)
    echo "unknown condition: $condition (use continuous or no_action)" >&2
    exit 2
    ;;
esac

repo=/scratch/xf810/nav/le-wm-nav-action
data_root=/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5
train_data="$data_root/nav_continuous_train.h5"
val_data="$data_root/nav_continuous_val.h5"

export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"

/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$train_data" \
  "data.validation_dataset.name=$val_data" \
  data.dataset.frameskip=5 \
  data.validation_dataset.frameskip=5 \
  output_model_name="lewm_vlnce7_f5_smoke_${condition}" \
  subdir="vlnce7_f5_smoke_${condition}_${SLURM_JOB_ID}" \
  seed=3072 \
  num_preds=1 \
  trainer.max_epochs=1 \
  +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=32 \
  loader.num_workers=4 \
  loader.persistent_workers=true \
  loader.prefetch_factor=2 \
  loader.pin_memory=true
