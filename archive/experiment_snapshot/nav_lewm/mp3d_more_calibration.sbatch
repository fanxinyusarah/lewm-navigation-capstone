#!/bin/bash
#SBATCH --job-name=mp3d-more-calibrate
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-more-calibrate-%j.out
set -euo pipefail
export VALIDATION_SCENE="${1:?scene required}"
export MAGNUM_LOG=quiet
export CALIBRATION_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/mp3d_more_motion_${SLURM_JOB_ID}.json"
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/mp3d_more_calibration.py
