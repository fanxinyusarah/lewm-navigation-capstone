#!/bin/sh
# Extract the four newly downloaded archives used by the fixed seven-scene set.
set -eu

raw_root=/scratch/xf810/lewm_data/interndata_v05mini_raw/vln_ce/traj_data/r2r
extract_root=/scratch/xf810/lewm_data/interndata_v05mini_extract

for scene in XcA2TqTSSAj GdvgFV5R1Z5 Pm6F8kyY3z2 D7G3Y4RVNrH; do
  tar -xzf "$raw_root/$scene.tar.gz" -C "$extract_root"
  printf 'extracted: %s\n' "$scene"
done
