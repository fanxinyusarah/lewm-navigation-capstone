#!/bin/bash
#SBATCH --job-name=lewm-planner-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-planner-smoke-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
planner=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/planner
export PYTHONPATH="$planner:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u "$planner/planning_checkpoint_smoke.py" \
  --model mp3d_f8_s3072_21577055/weights_epoch_10.pt \
  --output /scratch/xf810/lewm_runs/diagnostics/planning_checkpoint_smoke_21577055.json
