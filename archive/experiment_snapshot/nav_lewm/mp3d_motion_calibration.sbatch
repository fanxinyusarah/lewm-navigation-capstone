#!/bin/bash
#SBATCH --job-name=mp3d-motion-calibrate
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-motion-calibrate-%j.out
set -euo pipefail
export MAGNUM_LOG=quiet
export CALIBRATION_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/mp3d_motion_calibration_${SLURM_JOB_ID}.json"
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/mp3d_motion_calibration.py
