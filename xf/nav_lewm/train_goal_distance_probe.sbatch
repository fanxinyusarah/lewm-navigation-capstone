#!/bin/bash
#SBATCH --job-name=own-goal-distance
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-goal-distance-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export PYTHONPATH=/scratch/xf810/lewm_data/b1_geometry_audit:/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
export STABLEWM_HOME=/scratch/xf810/lewm_runs
cd /scratch/xf810/nav/le-wm-nav-action
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/own_calibration_20261114/train_goal_distance_probe.py --pairs "${PAIRS:-6000}" --val-pairs "${VAL_PAIRS:-2000}" --output "/scratch/xf810/lewm_runs/diagnostics/own_goal_distance_${SLURM_JOB_ID}.json"
