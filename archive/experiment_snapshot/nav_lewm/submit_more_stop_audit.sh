#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/more_stop_audit_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicates' >&2; exit 1; fi
touch "$manifest"
for scene in JF19kD82Mey jtcxE69GiFV; do
 model=b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt
 smoke=$(sbatch --parsable "$dir/mp3d_more_stop_audit.sbatch" "$model" 2 "$scene")
 job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/mp3d_more_stop_audit.sbatch" "$model" 60 "$scene")
 echo "scene=$scene smoke=$smoke audit=$job" | tee -a "$manifest"
done
