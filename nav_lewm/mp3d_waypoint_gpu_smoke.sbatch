#!/bin/bash
#SBATCH --job-name=mp3d-waypoint-gpu-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-waypoint-gpu-smoke-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_preflight
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.validate_hdf5 --train "$data/nav_waypoint5_train.h5" --val "$data/nav_waypoint5_val.h5" --representation continuous
/scratch/xf810/envs/lewm310/bin/python train_nav.py data=nav_continuous \
  "data.dataset.name=$data/nav_waypoint5_train.h5" "data.validation_dataset.name=$data/nav_waypoint5_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 \
  "output_model_name=lewm_mp3d_waypoint_smoke_${SLURM_JOB_ID}" "subdir=mp3d_waypoint_smoke_${SLURM_JOB_ID}" \
  seed=3072 num_preds=1 trainer.max_epochs=1 +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 loader.batch_size=16 \
  loader.num_workers=2 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
