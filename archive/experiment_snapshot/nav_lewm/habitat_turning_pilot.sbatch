#!/bin/bash
#SBATCH --job-name=lewm-turning-pilot
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-turning-pilot-%j.out
set -euo pipefail
model="${1:?model path required}"
mode="${2:-pilot}"
case "$mode" in smoke) episodes=2 ;; pilot) episodes=20 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1
export PYTHONPATH="$scripts:/scratch/xf810/lewm_data/navdp_mp3d_stride_study/planner:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$scripts/habitat_turning_pilot.py" \
  --model "$model" --episodes "$episodes" \
  --output "/scratch/xf810/lewm_runs/diagnostics/habitat_turning_${mode}_${SLURM_JOB_ID}.json"
