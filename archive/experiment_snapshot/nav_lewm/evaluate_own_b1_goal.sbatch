#!/bin/bash
#SBATCH --job-name=own-b1-goal
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-b1-goal-%j.out
set -euo pipefail
train_job="${1:?training job ID required}"
repo=/scratch/xf810/nav/le-wm-nav-action
base=/scratch/xf810/lewm_data/navdp_mp3d_stride_study
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$base/evaluate_goal_ranking.py" --stride 8 \
  --model "own_b1_full_${train_job}/weights_epoch_10.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/own_b1_goal_${train_job}.json" --max-samples 1024
