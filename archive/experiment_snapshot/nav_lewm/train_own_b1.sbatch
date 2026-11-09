#!/bin/bash
#SBATCH --job-name=own-b1
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-b1-%j.out
set -euo pipefail
mode="${1:?smoke or full}"
case "$mode" in smoke) epochs=1; batches=10 ;; full) epochs=10; batches=50 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1
data=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/full_f8
run="own_b1_${mode}_${SLURM_JOB_ID}"
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/train_own_b1.py" data=nav_continuous \
  "data.dataset.name=$data/nav_waypoint8_train.h5" "data.validation_dataset.name=$data/nav_waypoint8_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 num_preds=1 +inverse_weight=1.0 \
  "output_model_name=$run" "subdir=$run" seed=3072 "trainer.max_epochs=$epochs" \
  +trainer.log_every_n_steps=1 "+trainer.limit_train_batches=$batches" +trainer.limit_val_batches=20 \
  loader.batch_size=32 loader.num_workers=6 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
test -s "$STABLEWM_HOME/checkpoints/$run/weights_epoch_${epochs}.pt"
test -s "$STABLEWM_HOME/checkpoints/$run/inverse_head_epoch_${epochs}.pt"
