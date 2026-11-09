#!/bin/bash
#SBATCH --job-name=mp3d-raw-convert
#SBATCH --partition=cs
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-raw-convert-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/convert_validation_raw.py
