#!/bin/bash
#SBATCH --job-name=own-val-scenes-navmesh
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-val-scenes-navmesh-%A_%a.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
scenes=(sKLMLpTHeUy jh4fc5c5qoQ Vt2qJdWjCF2 759xd9YjKW5)
export VALIDATION_SCENE="${scenes[${SLURM_ARRAY_TASK_ID:?}]}"
base=/scratch/xf810/lewm_data/own_calibration_20261114
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u "$base/remaining_validation_navmesh.py"
