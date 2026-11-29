#!/bin/bash
#SBATCH --job-name=own-calib-pairs
#SBATCH --partition=cs
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-calib-pairs-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export PYTHONPATH=/scratch/xf810/lewm_data/own_calibration_20261114:/scratch/xf810/lewm_hdf5plugin
export CALIBRATION_OUTPUT="/scratch/xf810/lewm_runs/diagnostics/own_calibration_pairs_${SLURM_JOB_ID}"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/prepare_own_calibration_pairs.py
