#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/wide_pilot_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicates' >&2; exit 1; fi
touch "$manifest"
smoke=$(sbatch --parsable "$dir/mp3d_wide_pilot.sbatch" b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt 2)
echo "smoke=$smoke" | tee -a "$manifest"
for spec in 'b1 3072 long 21906974' 'b1 1 long 21906980' 'b1 2 long 21906988' 'control 3072 baseline 21906977' 'control 1 baseline 21906984' 'control 2 baseline 21906993'; do
 read -r kind seed mode train <<< "$spec"
 model="b1rep_xyt_s${seed}_${mode}_${train}/weights_epoch_30.pt"
 job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/mp3d_wide_pilot.sbatch" "$model" 60)
 echo "kind=$kind seed=$seed job=$job episodes=60" | tee -a "$manifest"
done
