#!/bin/bash
#SBATCH --job-name=b1-budget-history
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-budget-history-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
export PYTHONPATH="$scripts:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
idx=$SLURM_ARRAY_TASK_ID
if (( idx % 2 == 0 )); then kind=b1; run=b1rep_xyt_s3072_long_21906974; else kind=baseline; run=b1rep_xyt_s3072_baseline_21906977; fi
epoch=$(( (idx / 2 + 1) * 10 ))
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/evaluate_b1_rep.py" --rep xyt \
  --model "$run/weights_epoch_${epoch}.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/budget_history_${SLURM_ARRAY_JOB_ID}_${idx}_${kind}_epoch${epoch}.json" --max-samples 3200
