#!/bin/bash
#SBATCH --job-name=mp3d-xy-build
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-xy-build-%j.out
set -euo pipefail
stride="${1:?stride required}"
/scratch/xf810/envs/lewm310/bin/python -u /scratch/xf810/lewm_data/navdp_mp3d_stride_study/build_mp3d_xy.py --stride "$stride"
