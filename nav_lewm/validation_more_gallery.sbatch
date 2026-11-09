#!/bin/bash
#SBATCH --job-name=mp3d-raw-gallery
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-raw-gallery-%j.out
set -euo pipefail
export VALIDATION_SCENE="${1:?scene required}"
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
export MAGNUM_LOG=quiet
/scratch/xf810/envs/memnav-habitat-py39/bin/python -u /scratch/xf810/lewm_data/b1_geometry_audit/validation_more_gallery.py
