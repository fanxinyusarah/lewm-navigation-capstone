#!/bin/bash
#SBATCH --job-name=mp3d-waypoint-eval-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-waypoint-eval-smoke-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/navdp_mp3d_v01_audit/evaluate_mp3d_waypoint.py \
  --root /scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_preflight \
  --model lewm_mp3d_waypoint_smoke_21495759/weights_epoch_1.pt \
  --output /scratch/xf810/lewm_runs/diagnostics/mp3d_waypoint_eval_smoke_21495759.json --max-samples 64
