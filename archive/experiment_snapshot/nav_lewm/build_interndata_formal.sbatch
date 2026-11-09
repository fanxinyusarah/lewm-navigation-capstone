#!/bin/bash
# Build the pre-registered seven-scene VLN-CE HDF5 dataset for the first
# matched A0/A1 action-representation comparison. This is CPU/I/O only.
# Submit from /scratch/xf810/nav/le-wm-nav-action.
#SBATCH --job-name=lewm-nav-data7
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-data7-%j.out

set -euo pipefail

repo=/scratch/xf810/nav/le-wm-nav-action
input_root=/scratch/xf810/lewm_data/interndata_v05mini_extract
output_dir=/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5

if [ -e "$output_dir" ]; then
  echo "Refusing to overwrite existing output: $output_dir" >&2
  exit 2
fi

cd "$repo"
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"

/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.interndata_n1 \
  --input-root "$input_root" \
  --source-group vln_ce/r2r \
  --camera-view 125cm_0deg \
  --split-json nav_lewm/splits/interndata_v05mini_seven_scene.json \
  --output-dir "$output_dir"

# Refuse to treat construction as successful until each condition has the
# declared schema, integer-token bounds where applicable, and no scene shared
# between training and validation.
for representation in continuous discrete; do
  /scratch/xf810/envs/lewm310/bin/python -m nav_lewm.validate_hdf5 \
    --train "$output_dir/nav_${representation}_train.h5" \
    --val "$output_dir/nav_${representation}_val.h5" \
    --representation "$representation"
done
