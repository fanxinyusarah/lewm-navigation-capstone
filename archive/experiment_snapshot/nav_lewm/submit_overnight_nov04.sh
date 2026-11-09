#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/overnight_nov04_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicate submission' >&2; exit 1; fi
touch "$manifest"
for rep in xyt dbin; do
  smoke=$(sbatch --parsable "$dir/b1_control_train.sbatch" "$rep" 3072 baseline-smoke)
  echo "control_smoke rep=$rep job=$smoke" | tee -a "$manifest"
  for seed in 3072 1 2; do
    train=$(sbatch --parsable --dependency="afterok:$smoke" "$dir/b1_control_train.sbatch" "$rep" "$seed" baseline)
    echo "control_train rep=$rep seed=$seed job=$train" | tee -a "$manifest"
    eval=$(sbatch --parsable --dependency="afterok:$train" "$dir/b1_control_eval.sbatch" "$rep" "$seed" "$train" baseline)
    echo "control_eval rep=$rep seed=$seed job=$eval" | tee -a "$manifest"
    diag=$(sbatch --parsable --dependency="afterok:$eval" "$dir/b1_control_diagnostics.sbatch" "$rep" "$seed" "$train" baseline)
    echo "control_diagnose rep=$rep seed=$seed job=$diag" | tee -a "$manifest"
    if [[ "$rep" == xyt && "$seed" == 3072 ]]; then xyt_control=$train; fi
  done
  train=$(sbatch --parsable "$dir/b1_long_train.sbatch" "$rep" 2 long)
  echo "b1_train rep=$rep seed=2 job=$train" | tee -a "$manifest"
  eval=$(sbatch --parsable --dependency="afterok:$train" "$dir/b1_long_eval.sbatch" "$rep" 2 "$train" long)
  echo "b1_eval rep=$rep seed=2 job=$eval" | tee -a "$manifest"
  diag=$(sbatch --parsable --dependency="afterok:$eval" "$dir/b1_long_diagnostics.sbatch" "$rep" 2 "$train" long)
  echo "b1_diagnose rep=$rep seed=2 job=$diag" | tee -a "$manifest"
done
inventory=$(sbatch --parsable "$dir/audit_scene_n1_archive.sbatch")
echo "scene_inventory job=$inventory" | tee -a "$manifest"
# Smoke-test the actual MP3D simulator/model bridge before running longer pilots.
smoke=$(sbatch --parsable "$dir/mp3d_turning_pilot.sbatch" \
  b1rep_xyt_s3072_full_21733818/weights_epoch_10.pt 2)
echo "mp3d_planning_smoke job=$smoke" | tee -a "$manifest"
pilot=$(sbatch --parsable --dependency="afterok:$smoke:21860322" "$dir/mp3d_turning_pilot.sbatch" \
  b1rep_xyt_s3072_long_21860322/weights_epoch_30.pt 20)
echo "mp3d_b1_pilot job=$pilot" | tee -a "$manifest"
pilot=$(sbatch --parsable --dependency="afterok:$smoke:$xyt_control" "$dir/mp3d_turning_pilot.sbatch" \
  "b1rep_xyt_s3072_baseline_${xyt_control}/weights_epoch_30.pt" 20)
echo "mp3d_control_pilot job=$pilot" | tee -a "$manifest"
