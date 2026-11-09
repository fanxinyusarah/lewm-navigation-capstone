#!/bin/bash
#SBATCH --job-name=mp3d-stride-aligned-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-stride-aligned-smoke-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
base=/scratch/xf810/lewm_data/navdp_mp3d_stride_study
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$base/evaluate_stride_aligned.py" \
  --root4 "$base/preflight_f4" --root5 /scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full --root8 "$base/preflight_f8" \
  --model4 mp3d_f4_smoke_21577037/weights_epoch_1.pt \
  --model5 mp3d_waypoint_continuous_s3072_21495786/weights_epoch_10.pt \
  --model8 mp3d_f8_smoke_21577038/weights_epoch_1.pt \
  --output /scratch/xf810/lewm_runs/diagnostics/mp3d_stride_aligned_smoke.json --max-samples 64
