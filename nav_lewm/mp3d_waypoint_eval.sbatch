#!/bin/bash
#SBATCH --job-name=mp3d-waypoint-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-waypoint-eval-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
model="${1:-mp3d_waypoint_continuous_s3072_21495786/weights_epoch_10.pt}"
output="${2:-/scratch/xf810/lewm_runs/diagnostics/mp3d_waypoint_21495786_controls.json}"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/navdp_mp3d_v01_audit/evaluate_mp3d_waypoint.py --model "$model" --output "$output"
