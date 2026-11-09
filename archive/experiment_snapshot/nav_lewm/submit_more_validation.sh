#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/more_validation_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicate submission' >&2; exit 1; fi
touch "$manifest"
for scene in JF19kD82Mey jtcxE69GiFV; do
 convert=$(sbatch --parsable "$dir/convert_more_validation.sbatch" "$scene")
 smoke=$(sbatch --parsable --dependency="afterok:$convert" "$dir/validation_more_smoke.sbatch" "$scene")
 gallery=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/validation_more_gallery.sbatch" "$scene")
 echo "scene=$scene convert=$convert smoke=$smoke gallery=$gallery" | tee -a "$manifest"
done
