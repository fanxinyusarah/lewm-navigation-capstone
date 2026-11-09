#!/bin/bash
#SBATCH --job-name=mp3d-rollout
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-rollout-%j.out
set -euo pipefail
seed="${1:?seed required}"
training_job="${2:?training job required}"
samples="${3:-3200}"
tag="${4:-full}"
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/navdp_mp3d_v01_audit/evaluate_mp3d_rollout.py \
  --model "mp3d_waypoint_continuous_s${seed}_${training_job}/weights_epoch_10.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/mp3d_rollout_s${seed}_${tag}.json" \
  --max-samples "$samples"
