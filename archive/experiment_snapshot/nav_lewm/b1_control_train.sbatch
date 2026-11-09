#!/bin/bash
#SBATCH --job-name=b1-long-train
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-rep-train-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
rep="${1:?representation required}"
seed="${2:?seed required}"
mode="${3:?smoke or full}"
case "$rep" in xy|xyt|xysc|disc|dbin|concat) ;; *) exit 2 ;; esac
case "$mode" in baseline-smoke) epochs=1; batches=10; inv=0.0 ;; baseline) epochs=30; batches=100; inv=0.0 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
data=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/$rep
run="b1rep_${rep}_s${seed}_${mode}_${SLURM_JOB_ID}"
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/train_own_b1_reps.py" data=nav_continuous \
  "data.dataset.name=$data/nav_waypoint8_train.h5" "data.validation_dataset.name=$data/nav_waypoint8_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 num_preds=1 "+inverse_weight=$inv" \
  "+b1_rep=$rep" "output_model_name=$run" "subdir=$run" "seed=$seed" "trainer.max_epochs=$epochs" \
  +trainer.log_every_n_steps=1 "+trainer.limit_train_batches=$batches" +trainer.limit_val_batches=20 \
  loader.batch_size=32 loader.num_workers=6 loader.persistent_workers=true loader.prefetch_factor=2 loader.pin_memory=true
test -s "$STABLEWM_HOME/checkpoints/$run/weights_epoch_${epochs}.pt"
test -s "$STABLEWM_HOME/checkpoints/$run/inverse_head_epoch_${epochs}.pt"
