#!/bin/bash
#SBATCH --job-name=lewm-gen-data
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-gen-data-%j.out
set -euo pipefail
cd /scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH=/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.build_generalization \
  --source-root /scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5 \
  --output-root /scratch/xf810/lewm_data/generalization_waypoint5_v2 \
  --singleton-policy train-only
