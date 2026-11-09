#!/bin/bash
# Two-scene diagnostic pilot only: raw base x/y/yaw action sequence.
# Not a full-data baseline or a closed-loop planning experiment.
#SBATCH --job-name=lewm-mp3d-pilot
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-pilot-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data/navdp_mp3d_v01_smoke
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.validate_hdf5 --train "$data/nav_continuous_train.h5" --val "$data/nav_continuous_val.h5" --representation continuous
/scratch/xf810/envs/lewm310/bin/python train_nav.py data=nav_continuous \
  "data.dataset.name=$data/nav_continuous_train.h5" \
  "data.validation_dataset.name=$data/nav_continuous_val.h5" \
  data.dataset.frameskip=5 data.validation_dataset.frameskip=5 \
  "output_model_name=lewm_mp3d_v01_pilot_${SLURM_JOB_ID}" \
  "subdir=mp3d_v01_pilot_${SLURM_JOB_ID}" seed=3072 num_preds=1 \
  trainer.max_epochs=10 +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches=20 +trainer.limit_val_batches=5 \
  loader.batch_size=16 loader.num_workers=2 loader.persistent_workers=true \
  loader.prefetch_factor=2 loader.pin_memory=true
