#!/bin/bash
# A3: one composed 5-source-frame waypoint per adjacent pre-strided image.
# Usage: sbatch lewm_waypoint5.sbatch continuous 3072 [smoke|formal]
#        sbatch lewm_waypoint5.sbatch no_action 3072 [smoke|formal]
# `smoke` is intentionally tiny and must succeed before any formal job runs.
#SBATCH --job-name=lewm-waypoint5
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-waypoint5-%j.out
set -euo pipefail
condition="${1:?continuous or no_action required}"
seed="${2:?seed required}"
mode="${3:-formal}"
case "$condition" in continuous) data_name=nav_continuous ;; no_action) data_name=nav_no_action ;; *) exit 2 ;; esac
case "$mode" in smoke|formal) ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
data_root=/scratch/xf810/lewm_data/interndata_v05mini_7scene_waypoint5_hdf5
for split in train val; do test -f "$data_root/nav_waypoint5_${split}.h5" || { echo "missing waypoint5 $split" >&2; exit 2; }; done
train_batches=50; val_batches=10; epochs=10
if [ "$mode" = smoke ]; then train_batches=2; val_batches=1; epochs=1; fi
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$data_root/nav_waypoint5_train.h5" \
  "data.validation_dataset.name=$data_root/nav_waypoint5_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 \
  output_model_name="lewm_vlnce7_waypoint5_${condition}_s${seed}" \
  subdir="waypoint5_${condition}_s${seed}_${SLURM_JOB_ID}" seed="$seed" num_preds=1 \
  trainer.max_epochs="$epochs" +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches="$train_batches" +trainer.limit_val_batches="$val_batches" \
  loader.batch_size=32 loader.num_workers=6 loader.persistent_workers=true \
  loader.prefetch_factor=2 loader.pin_memory=true
