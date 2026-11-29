#!/bin/bash
#SBATCH --job-name=own-calib-convert
#SBATCH --partition=cs
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-calib-convert-%j.out
set -euo pipefail
export VALIDATION_SCENE="${1:?scene required}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/convert_own_calibration_scene.py
