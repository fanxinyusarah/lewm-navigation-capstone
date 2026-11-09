#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/online_stop_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicates' >&2; exit 1; fi
touch "$manifest"
for scene in JF19kD82Mey jtcxE69GiFV; do
 model=b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt
 smoke=$(sbatch --parsable "$dir/mp3d_online_stop.sbatch" "$model" 2 "$scene")
 job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/mp3d_online_stop.sbatch" "$model" 60 "$scene")
 echo "scene=$scene smoke=$smoke online=$job" | tee -a "$manifest"
done
