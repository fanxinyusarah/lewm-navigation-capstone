#!/bin/bash
# One diagnostic protocol, isolated from the earlier A3 experiments.
#SBATCH --job-name=lewm-generalization
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-generalization-%j.out
set -euo pipefail
condition="${1:?continuous or no_action}"
seed="${2:?seed required}"
mode="${3:-formal}"
case "$condition" in continuous) data_name=nav_continuous ;; no_action) data_name=nav_no_action ;; *) exit 2 ;; esac
case "$mode" in formal|smoke|smoke_logfix1) ;; *) exit 2 ;; esac
case "$seed" in ''|*[!0-9]*) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data/generalization_waypoint5_v2
test -f "$data/READY.json"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
# Use W&B's offline run format until the user's online workspace is configured.
export WANDB_MODE=offline
export WANDB_DIR=/scratch/xf810/lewm_runs/wandb
mkdir -p "$WANDB_DIR"
cd "$repo"
epochs=10; batches=50; validation=10
if [ "$mode" != formal ]; then epochs=1; batches=2; validation=1; fi
/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" "data.dataset.name=$data/train.h5" \
  "data.validation_dataset.name=$data/seen_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 \
  output_model_name="lewm_genv2_${mode}_${condition}_s${seed}" \
  subdir="genv2_${mode}_${condition}_s${seed}_${SLURM_JOB_ID}" \
  seed="$seed" num_preds=1 trainer.max_epochs="$epochs" \
  +trainer.limit_train_batches="$batches" +trainer.limit_val_batches="$validation" \
  +trainer.log_every_n_steps=1 loader.batch_size=32 loader.num_workers=6 \
  loader.persistent_workers=true loader.pin_memory=true loader.prefetch_factor=2 \
  wandb.enabled=true wandb.config.entity=null wandb.config.project=fxy-capstone-lewm \
  +wandb.config.mode=offline
