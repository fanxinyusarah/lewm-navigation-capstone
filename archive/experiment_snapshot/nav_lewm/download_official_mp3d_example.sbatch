#!/bin/bash
#SBATCH --job-name=mp3d-example-audit
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-example-audit-%j.out
set -euo pipefail
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/mp3d_example_scripts/download_official_mp3d_example.py
