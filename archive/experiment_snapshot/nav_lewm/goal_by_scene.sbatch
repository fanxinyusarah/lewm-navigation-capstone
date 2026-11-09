#!/bin/bash
#SBATCH --job-name=goal-by-scene
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/goal-by-scene-%j.out
set -euo pipefail
model_job="${1:?model job required}"
repo=/scratch/xf810/nav/le-wm-nav-action
planner=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/planner
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$planner/evaluate_goal_by_scene.py" \
  --stride 8 --model "mp3d_f8_s3072_${model_job}/weights_epoch_10.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/goal_by_scene_f8_s3072_${model_job}.json" --max-samples 1024
