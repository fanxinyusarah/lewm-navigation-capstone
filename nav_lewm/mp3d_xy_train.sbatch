#!/bin/bash
#SBATCH --job-name=mp3d-xy-train
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-xy-train-%j.out
set -euo pipefail
stride="${1:?stride required}"
seed="${2:?seed required}"
mode="${3:-full}"
case "$stride" in 4|8) ;; *) exit 2 ;; esac
case "$seed" in ''|*[!0-9]*) exit 2 ;; esac
case "$mode" in
  smoke) epochs=1; batches=2; val_batches=1 ;;
  full) epochs=10; batches=50; val_batches=20 ;;
  *) exit 2 ;;
esac
repo=/scratch/xf810/nav/le-wm-nav-action
data="/scratch/xf810/lewm_data/navdp_mp3d_stride_study/xy_f${stride}"
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python train_nav_xy.py data=nav_continuous \
  "data.dataset.name=$data/nav_waypoint${stride}_train.h5" "data.validation_dataset.name=$data/nav_waypoint${stride}_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 \
  "output_model_name=mp3d_xy_f${stride}_s${seed}_${SLURM_JOB_ID}" "subdir=mp3d_xy_f${stride}_s${seed}_${SLURM_JOB_ID}" \
  "seed=$seed" num_preds=1 "trainer.max_epochs=$epochs" +trainer.log_every_n_steps=1 \
  "+trainer.limit_train_batches=$batches" "+trainer.limit_val_batches=$val_batches" loader.batch_size=32 \
  loader.num_workers=6 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
