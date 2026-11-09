#!/bin/bash
# Queue the formal pipeline only after the independently launched archive
# extraction has completed and every pre-registered scene has the expected
# episode directory. The two GPU jobs depend on an *afterok* CPU data build;
# if construction or validation fails, neither GPU job can start.
set -euo pipefail

repo=/scratch/xf810/nav/le-wm-nav-action
input_root=/scratch/xf810/lewm_data/interndata_v05mini_extract
output_dir=/scratch/xf810/lewm_data/interndata_v05mini_7scene_lewm_hdf5

while pgrep -f '[e]xtract_interndata_scenes.sh' >/dev/null; do
  sleep 60
done

for scene in gZ6f7yhEvPG YmJkqBEsHnH HxpKQynjfin XcA2TqTSSAj GdvgFV5R1Z5 Pm6F8kyY3z2 D7G3Y4RVNrH; do
  test -d "$input_root/$scene/data/chunk-000"
  test -d "$input_root/$scene/videos/chunk-000/observation.images.rgb.125cm_0deg"
done

if [ -e "$output_dir" ]; then
  echo "Refusing to queue an overwrite of $output_dir" >&2
  exit 2
fi

cd "$repo"
data_job="$(sbatch --parsable nav_lewm/build_interndata_formal.sbatch)"
continuous_job="$(sbatch --parsable --dependency="afterok:${data_job}" nav_lewm/lewm_nav_formal.sbatch continuous)"
discrete_job="$(sbatch --parsable --dependency="afterok:${data_job}" nav_lewm/lewm_nav_formal.sbatch discrete)"

printf 'data_build_job=%s\ncontinuous_job=%s\ndiscrete_job=%s\n' \
  "$data_job" "$continuous_job" "$discrete_job"
