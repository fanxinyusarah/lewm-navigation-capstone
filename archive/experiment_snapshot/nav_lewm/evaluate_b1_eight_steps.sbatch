#!/bin/bash
#SBATCH --job-name=xyt-rollout-8step
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/xyt-rollout-8step-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
model="${1:?model required}"
samples="${2:?sample count required}"
repo=/scratch/xf810/nav/le-wm-nav-action
dir=/scratch/xf810/lewm_data/b1_geometry_audit
export PYTHONPATH="$dir:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$dir/evaluate_b1_eight_steps.py" \
 --rep xyt --model "$model" --max-samples "$samples" \
 --output "/scratch/xf810/lewm_runs/diagnostics/xyt_eight_step_${SLURM_JOB_ID}.json"
