#!/bin/bash
#SBATCH --job-name=b1-rep-data
#SBATCH --partition=cs
#SBATCH --qos=cpu48
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/b1-rep-data-%j.out
set -euo pipefail
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
export PYTHONPATH="$scripts:/scratch/xf810/lewm_hdf5plugin"
case "${1:-full}" in
  preflight) /scratch/xf810/envs/lewm310/bin/python -u "$scripts/build_b1_representations.py" --preflight ;;
  full) /scratch/xf810/envs/lewm310/bin/python -u "$scripts/build_b1_representations.py" ;;
  *) exit 2 ;;
esac
