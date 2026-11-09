#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/val_stop_audit_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicates' >&2; exit 1; fi
touch "$manifest"
smoke=$(sbatch --parsable "$dir/mp3d_val_stop_audit.sbatch" b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt 2)
echo "smoke=$smoke" | tee -a "$manifest"
for spec in 'b1 long 21906974' 'control baseline 21906977'; do
 read -r kind mode train <<< "$spec"
 job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/mp3d_val_stop_audit.sbatch" "b1rep_xyt_s3072_${mode}_${train}/weights_epoch_30.pt" 60)
 echo "kind=$kind job=$job episodes=60" | tee -a "$manifest"
done
