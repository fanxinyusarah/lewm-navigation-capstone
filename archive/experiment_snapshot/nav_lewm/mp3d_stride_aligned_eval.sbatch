#!/bin/bash
#SBATCH --job-name=mp3d-stride-aligned-eval
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-stride-aligned-%j.out
set -euo pipefail
seed="${1:?seed required}"
job4="${2:?stride 4 job required}"
job5="${3:?stride 5 job required}"
job8="${4:?stride 8 job required}"
repo=/scratch/xf810/nav/le-wm-nav-action
base=/scratch/xf810/lewm_data/navdp_mp3d_stride_study
export PYTHONPATH="$repo:$repo/nav_lewm:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$base/evaluate_stride_aligned.py" \
  --root4 "$base/full_f4" --root5 /scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full --root8 "$base/full_f8" \
  --model4 "mp3d_f4_s${seed}_${job4}/weights_epoch_10.pt" \
  --model5 "mp3d_waypoint_continuous_s${seed}_${job5}/weights_epoch_10.pt" \
  --model8 "mp3d_f8_s${seed}_${job8}/weights_epoch_10.pt" \
  --output "/scratch/xf810/lewm_runs/diagnostics/mp3d_stride_aligned_s${seed}.json" --max-samples 3200
