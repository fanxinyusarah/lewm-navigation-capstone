#!/bin/bash
#SBATCH --job-name=mp3d-waypoint-full
#SBATCH --partition=cs
#SBATCH --qos=cpu48
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-full-convert-%j.out
set -euo pipefail
base=/scratch/xf810/lewm_data/navdp_mp3d_v01_audit
out=/scratch/xf810/lewm_data/navdp_mp3d_v01_waypoint_full
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin"
py=/scratch/xf810/envs/lewm310/bin/python
"$py" -u "$base/build_mp3d_waypoint.py" --output "$out"
"$py" -m nav_lewm.validate_hdf5 --train "$out/nav_waypoint5_train.h5" --val "$out/nav_waypoint5_val.h5" --representation continuous
echo 'FULL_TRAIN_VAL_READY'
