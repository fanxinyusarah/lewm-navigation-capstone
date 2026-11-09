#!/bin/bash
# Run one small, real-navigation-data LeWM training/validation smoke.
# Usage: sbatch nav_lewm/lewm_nav_real_smoke.sbatch continuous
#        sbatch nav_lewm/lewm_nav_real_smoke.sbatch discrete
#
# This is not the capstone comparison budget. It verifies that the matched
# VLN-CE HDF5 data, action encoder, objective, metrics, and checkpoint path
# work end-to-end before a longer A0/A1 run is scheduled.
#SBATCH --job-name=lewm-nav-real
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-real-%j.out

set -euo pipefail

condition="${1:?pass continuous or discrete}"
case "$condition" in
  continuous)
    data_name="nav_continuous"
    model_override=()
    ;;
  discrete)
    data_name="nav_discrete"
    model_override=("model=lewm_discrete_tokens")
    ;;
  *)
    echo "unknown condition: $condition" >&2
    exit 2
    ;;
esac

repo=/scratch/xf810/nav/le-wm-nav-action
data_root=/scratch/xf810/lewm_data/interndata_v05mini_lewm_hdf5
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo"
# Ten update steps are the smallest budget that produces useful train/val
# diagnostics while keeping this a bounded integration check. Seed is shared
# across A0/A1 and applied before model construction in train_nav.py.
/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$data_root/nav_${condition}_train.h5" \
  "data.validation_dataset.name=$data_root/nav_${condition}_val.h5" \
  "${model_override[@]}" \
  output_model_name="lewm_vlnce_${condition}_smoke_s3072" \
  subdir="vlnce_real_smoke_${condition}_${SLURM_JOB_ID}" \
  seed=3072 \
  trainer.max_epochs=1 \
  +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches=10 \
  +trainer.limit_val_batches=4 \
  loader.batch_size=4 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null
