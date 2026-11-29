#!/bin/bash
#SBATCH --job-name=b1-validnorm
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-validnorm-%j.out
set -euo pipefail
kind="${1:?b1 or baseline}"
case "$kind" in b1) inv=1.0 ;; baseline) inv=0.0 ;; *) exit 2 ;; esac
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
root=/scratch/xf810/lewm_data/b1_geometry_audit
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
data=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt
run="validnorm_${kind}_s3072_${SLURM_JOB_ID}"
export PYTHONPATH="$root:$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$root/train_b1_validnorm.py" data=nav_continuous \
  "data.dataset.name=$data/nav_waypoint8_train.h5" "data.validation_dataset.name=$data/nav_waypoint8_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 num_preds=1 "+inverse_weight=$inv" \
  +b1_rep=xyt "output_model_name=$run" "subdir=$run" seed=3072 trainer.max_epochs=30 \
  +trainer.log_every_n_steps=1 +trainer.limit_train_batches=100 +trainer.limit_val_batches=20 \
  loader.batch_size=32 loader.num_workers=6 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
test -s "$STABLEWM_HOME/checkpoints/$run/weights_epoch_30.pt"
