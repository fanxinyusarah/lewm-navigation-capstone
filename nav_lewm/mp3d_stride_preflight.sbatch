#!/bin/bash
#SBATCH --job-name=mp3d-stride-preflight
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/mp3d-stride-preflight-%j.out
set -euo pipefail
base=/scratch/xf810/lewm_data/navdp_mp3d_stride_study
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin"
py=/scratch/xf810/envs/lewm310/bin/python
"$py" "$base/test_mp3d_waypoint.py"
for stride in 4 8; do
  out="$base/preflight_f${stride}"
  "$py" -u "$base/build_mp3d_waypoint.py" --output "$out" --limit-scenes 1 --stride "$stride"
  "$py" -m nav_lewm.validate_hdf5 --train "$out/nav_waypoint${stride}_train.h5" --val "$out/nav_waypoint${stride}_val.h5" --representation continuous
done
echo 'STRIDE_PREFLIGHT_PASSED'
