#!/bin/bash
#SBATCH --job-name=mp3d-stride-data
#SBATCH --partition=cs
#SBATCH --qos=cpu48
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-stride-data-%j.out
set -euo pipefail
stride="${1:?stride required}"
case "$stride" in 4|8) ;; *) exit 2 ;; esac
base=/scratch/xf810/lewm_data/navdp_mp3d_stride_study
out="$base/full_f${stride}"
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin"
py=/scratch/xf810/envs/lewm310/bin/python
"$py" -u "$base/build_mp3d_waypoint.py" --output "$out" --stride "$stride"
"$py" -m nav_lewm.validate_hdf5 --train "$out/nav_waypoint${stride}_train.h5" --val "$out/nav_waypoint${stride}_val.h5" --representation continuous
echo "STRIDE_${stride}_FULL_DATA_READY"
