#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/probe_protocol_manifest.txt"
if [[ -e "$manifest" ]];then echo 'Manifest exists; refusing duplicate submission' >&2;exit 1;fi
touch "$manifest"
smoke=$(sbatch --parsable "$dir/probe_protocol_comparison.sbatch" b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt 64 64)
echo "smoke=$smoke" | tee -a "$manifest"
for spec in 'b1 3072 long 21906974' 'b1 1 long 21906980' 'b1 2 long 21906988' 'control 3072 baseline 21906977' 'control 1 baseline 21906984' 'control 2 baseline 21906993';do
 read -r kind seed mode train <<< "$spec"
 job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/probe_protocol_comparison.sbatch" "b1rep_xyt_s${seed}_${mode}_${train}/weights_epoch_30.pt" 4096 4096)
 echo "kind=$kind seed=$seed job=$job" | tee -a "$manifest"
done
