#!/bin/bash
#SBATCH --job-name=habitat-motion-check
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/habitat-motion-check-%j.out
set -euo pipefail
export MAGNUM_LOG=quiet
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u /scratch/xf810/lewm_data/habitat_planning_smoke/habitat_motion_calibration.py
