#!/bin/bash
#SBATCH --job-name=scene-n1-download
#SBATCH --partition=cs
#SBATCH --qos=cpu48
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/scene-n1-download-%j.out
set -euo pipefail
export HF_HOME=/scratch/xf810/.huggingface
export HF_HUB_CACHE=/scratch/xf810/.huggingface/hub
export HF_XET_CACHE=/scratch/xf810/.huggingface/xet
export TMPDIR=/scratch/xf810/lewm_data/scene_n1_official/tmp
mkdir -p "$TMPDIR"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/mp3d_example_scripts/download_scene_n1.py
