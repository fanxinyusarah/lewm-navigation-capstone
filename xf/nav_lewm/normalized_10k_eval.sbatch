#!/bin/bash
#SBATCH --job-name=own-nmse8
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-nmse8-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/b1_geometry_audit
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
models=(budget10k_baseline_s3072_22484807 budget10k_b1_s3072_22484810 budget10k_baseline_s1_22500349 budget10k_b1_s1_22500354 budget10k_baseline_s2_22500360 budget10k_b1_s2_22500365)
idx="${SLURM_ARRAY_TASK_ID:-0}"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/normalized_10k_eval.py" --rep xyt \
  --model "${models[$idx]}/weights_epoch_100.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/own_nmse8_${SLURM_JOB_ID}_${idx}.json" \
  --max-samples "${MAX_SAMPLES:-1024}"
