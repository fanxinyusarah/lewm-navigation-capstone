#!/bin/bash
#SBATCH --job-name=own-motion-calib
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-motion-calib-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
scenes=(JF19kD82Mey jtcxE69GiFV)
export VALIDATION_SCENE="${scenes[$SLURM_ARRAY_TASK_ID]}"
export CALIBRATION_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/own_random_heading_motion_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.json"
export MAGNUM_LOG=quiet
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/own_random_heading_motion.py
