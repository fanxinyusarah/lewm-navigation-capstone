#!/bin/bash
# Formal NavDP-style navigation action-chunk comparison.
# Usage: sbatch nav_lewm/lewm_nav_frameskip5.sbatch continuous 3072
#        sbatch nav_lewm/lewm_nav_frameskip5.sbatch no_action 3072
#        sbatch nav_lewm/lewm_nav_frameskip5.sbatch discrete 3072 [smoke]
#
# The dataset reader samples RGB at t, t+5, t+10, t+15 and keeps every raw
# action between adjacent sampled images.  Each continuous action input is
# thus a 5-step local waypoint chunk (15 values), rather than an unmatched
# single-frame displacement.  num_preds remains 1 so each action chunk is
# paired with the next sampled image latent.  This follows LeWM's documented
# frameskip convention and is the Phase-1 A0/A2 action-use comparison.
#SBATCH --job-name=lewm-nav-f5
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-f5-%j.out

set -euo pipefail

condition="${1:?pass continuous, discrete, or no_action}"
seed="${2:?pass integer seed}"
mode="${3:-formal}"
case "$seed" in
  ''|*[!0-9]*)
    echo "seed must be a non-negative integer" >&2
    exit 2
    ;;
esac
case "$condition" in
  continuous)
    data_name="nav_continuous"
    data_source="continuous"
    model_override=()
    ;;
  discrete)
    data_name="nav_discrete"
    data_source="discrete"
    model_override=("model=lewm_discrete_tokens")
    ;;
  no_action)
    data_name="nav_no_action"
    data_source="continuous"
    model_override=()
    ;;
  *)
    echo "unknown condition: $condition (use continuous, discrete, or no_action)" >&2
    exit 2
    ;;
esac
case "$mode" in formal|smoke) ;; *) echo "mode must be formal or smoke" >&2; exit 2 ;; esac

repo=/scratch/xf810/nav/le-wm-nav-action
data_root=/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5
train_data="$data_root/nav_${data_source}_train.h5"
val_data="$data_root/nav_${data_source}_val.h5"

if [ ! -f "$train_data" ] || [ ! -f "$val_data" ]; then
  echo "Expected validated formal HDF5 files are missing." >&2
  exit 2
fi

export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"

train_batches=50
val_batches=10
epochs=10
if [ "$mode" = smoke ]; then
  train_batches=2
  val_batches=1
  epochs=1
fi

/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$train_data" \
  "data.validation_dataset.name=$val_data" \
  "${model_override[@]}" \
  data.dataset.frameskip=5 \
  data.validation_dataset.frameskip=5 \
  output_model_name="lewm_vlnce7_f5_${condition}_s${seed}" \
  subdir="vlnce7_f5_${condition}_s${seed}_${SLURM_JOB_ID}" \
  seed="$seed" \
  num_preds=1 \
  trainer.max_epochs="$epochs" \
  +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches="$train_batches" \
  +trainer.limit_val_batches="$val_batches" \
  loader.batch_size=32 \
  loader.num_workers=6 \
  loader.persistent_workers=true \
  loader.prefetch_factor=2 \
  loader.pin_memory=true
