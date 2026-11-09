#!/bin/bash
# Submit from the isolated /scratch/xf810/nav/le-wm-nav-action checkout.
# Usage: sbatch nav_lewm/lewm_nav_smoke.sbatch continuous
#        sbatch nav_lewm/lewm_nav_smoke.sbatch discrete
#
# This is deliberately a one-batch integration test on synthetic data.  It is
# not a scientific result and must complete before any real simulator data job.
#SBATCH --job-name=lewm-nav-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-smoke-%j.out

set -euo pipefail

condition="${1:?pass continuous or discrete}"
case "$condition" in
  continuous)
    data_name="nav_continuous"
    model_override=()
    ;;
  discrete)
    data_name="nav_discrete"
    model_override=("model=lewm_discrete_tokens")
    ;;
  *)
    echo "unknown condition: $condition" >&2
    exit 2
    ;;
esac

repo=/scratch/xf810/nav/le-wm-nav-action
data_root="$repo/smoke_nav_hdf5/data"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
# LeWM registers its HDF5 reader only when the existing hdf5plugin extension
# is importable.  The original TwoRoom run used this same site-local path.
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo"
# The upstream cosine scheduler needs at least two optimizer steps.
/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=$data_name" \
  "data.dataset.name=$data_root/nav_${condition}_train.h5" \
  "data.validation_dataset.name=$data_root/nav_${condition}_val.h5" \
  "${model_override[@]}" \
  output_model_name="lewm_nav_${condition}_smoke" \
  subdir="nav_action_smoke_${condition}_${SLURM_JOB_ID}" \
  trainer.max_epochs=1 \
  +trainer.limit_train_batches=2 \
  +trainer.limit_val_batches=1 \
  loader.batch_size=2 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null
