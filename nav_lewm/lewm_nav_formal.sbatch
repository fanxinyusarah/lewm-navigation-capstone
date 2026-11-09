#!/bin/bash
# First formal matched A0/A1 comparison on the pre-registered seven-scene
# VLN-CE subset. Usage: sbatch nav_lewm/lewm_nav_formal.sbatch continuous 3072
#                              sbatch nav_lewm/lewm_nav_formal.sbatch discrete 3072
#                              sbatch nav_lewm/lewm_nav_formal.sbatch no_action 3072
#
# Both conditions use the same official LeWM backbone, seed, scene split,
# prediction loss, SIGReg, optimizer, batch size, and 500-update budget.
# The only intended change is the representation/action encoder.
#SBATCH --job-name=lewm-nav7
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav7-%j.out

set -euo pipefail

condition="${1:?pass continuous or discrete}"
seed="${2:-3072}"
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

# With 10 epochs and 50 training batches/epoch, each representation receives
# exactly 500 optimizer updates. Batch 32 was selected to keep an L40S busy
# while remaining well below its memory capacity for the tiny LeWM backbone.
/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$train_data" \
  "data.validation_dataset.name=$val_data" \
  "${model_override[@]}" \
  output_model_name="lewm_vlnce7_${condition}_s${seed}" \
  subdir="vlnce7_${condition}_s${seed}_${SLURM_JOB_ID}" \
  seed="$seed" \
  trainer.max_epochs=10 \
  +trainer.log_every_n_steps=1 \
  +trainer.limit_train_batches=50 \
  +trainer.limit_val_batches=10 \
  loader.batch_size=32 \
  loader.num_workers=6 \
  loader.persistent_workers=true \
  loader.prefetch_factor=2 \
  loader.pin_memory=true
