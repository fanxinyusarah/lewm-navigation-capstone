#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/continuous_pilot_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicate submission' >&2; exit 1; fi
touch "$manifest"
smoke=$(sbatch --parsable "$dir/mp3d_continuous_pilot.sbatch" b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt 2)
echo "smoke=$smoke" | tee -a "$manifest"
for kind in b1 control; do
 if [[ "$kind" == b1 ]]; then checkpoint=b1rep_xyt_s3072_long_21906974/weights_epoch_30.pt
 else checkpoint=b1rep_xyt_s3072_baseline_21906977/weights_epoch_30.pt; fi
 job=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/mp3d_continuous_pilot.sbatch" "$checkpoint" 20)
 echo "pilot=$kind job=$job" | tee -a "$manifest"
done
