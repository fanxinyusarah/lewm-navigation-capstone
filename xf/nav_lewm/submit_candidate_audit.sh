#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/candidate_audit_manifest.txt"
if [[ -e "$manifest" ]];then echo 'Manifest exists; refusing duplicate submission' >&2;exit 1;fi
touch "$manifest"
for scene in JF19kD82Mey jtcxE69GiFV;do
 smoke=$(sbatch --parsable "$dir/mp3d_candidate_audit.sbatch" b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt 1 "$scene")
 echo "scene=$scene smoke=$smoke" | tee -a "$manifest"
 for spec in 'b1 long 21906974' 'control baseline 21906977';do
  read -r kind mode train <<< "$spec"
  job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/mp3d_candidate_audit.sbatch" "b1rep_xyt_s3072_${mode}_${train}/weights_epoch_30.pt" 10 "$scene")
  echo "scene=$scene kind=$kind job=$job episodes=10" | tee -a "$manifest"
 done
done
