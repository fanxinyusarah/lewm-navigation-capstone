#!/bin/bash
#SBATCH --job-name=lewm-habitat-loop
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-habitat-loop-%j.out
set -euo pipefail
mode="${1:?smoke or pilot}"
case "$mode" in smoke) episodes=2 ;; pilot) episodes=20 ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
planner=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/planner
export PYTHONPATH="$planner:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$planner/habitat_closed_loop_smoke.py" \
  --episodes "$episodes" --output "/scratch/xf810/lewm_runs/diagnostics/habitat_loop_${mode}_${SLURM_JOB_ID}.json"
