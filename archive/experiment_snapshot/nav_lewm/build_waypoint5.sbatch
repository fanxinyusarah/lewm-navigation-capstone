#!/bin/bash
# Build the A3 pre-strided waypoint dataset. It reads A0 HDF5 files and
# writes new files only; source datasets are never modified.
#SBATCH --job-name=lewm-waypoint5-data
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-waypoint5-data-%j.out
set -euo pipefail
repo=/scratch/xf810/nav/le-wm-nav-action
source_root=/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5
output_root=/scratch/xf810/lewm_data/interndata_v05mini_7scene_waypoint5_hdf5
if [ -e "$output_root" ]; then
  echo "Refusing to overwrite existing output: $output_root" >&2
  exit 2
fi
mkdir -p "$output_root"
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
for split in train val; do
  /scratch/xf810/envs/lewm310/bin/python -m nav_lewm.build_waypoint5_hdf5 \
    --source "$source_root/nav_continuous_${split}.h5" \
    --output "$output_root/nav_waypoint5_${split}.h5" --stride 5
done
/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.validate_hdf5 \
  --train "$output_root/nav_waypoint5_train.h5" \
  --val "$output_root/nav_waypoint5_val.h5" --representation continuous
