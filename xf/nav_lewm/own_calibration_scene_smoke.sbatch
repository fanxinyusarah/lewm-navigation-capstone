#!/bin/bash
#SBATCH --job-name=own-calib-smoke
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-calib-smoke-%j.out
set -euo pipefail
export VALIDATION_SCENE="${1:?scene required}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export MAGNUM_LOG=quiet
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/own_calibration_scene_smoke.py
