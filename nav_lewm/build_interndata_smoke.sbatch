#!/bin/bash
# Build the first real, scene-disjoint navigation HDF5 smoke dataset.
# This is CPU/I/O only: it deliberately requests no GPU.
# Submit from /scratch/xf810/nav/le-wm-nav-action.
#SBATCH --job-name=lewm-nav-data
#SBATCH --partition=cpu_short
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-nav-data-%j.out

set -euo pipefail

repo=/scratch/xf810/nav/le-wm-nav-action
input_root=/scratch/xf810/lewm_data/interndata_v05mini_extract
output_dir=/scratch/xf810/lewm_data/interndata_v05mini_lewm_hdf5

cd "$repo"
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"

/scratch/xf810/envs/lewm310/bin/python -m nav_lewm.interndata_n1 \
  --input-root "$input_root" \
  --source-group vln_ce/r2r \
  --camera-view 125cm_0deg \
  --split-json nav_lewm/splits/interndata_v05mini_three_scene.json \
  --output-dir "$output_dir"
