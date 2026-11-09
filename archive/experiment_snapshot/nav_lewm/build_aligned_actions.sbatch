#!/bin/bash
#SBATCH --job-name=lewm-aligned-data
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-aligned-data-%j.out
set -euo pipefail
cd /scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH=/scratch/xf810/nav/le-wm-nav-action:/scratch/xf810/lewm_hdf5plugin
/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.build_aligned_actions \
  --reference-root /scratch/xf810/lewm_data/generalization_waypoint5_v2 \
  --output-root /scratch/xf810/lewm_data/generalization_v2_aligned_actions \
  --check-loader
