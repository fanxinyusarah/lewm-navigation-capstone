#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/recovery_nov05_manifest.txt"
if [[ -e "$manifest" ]]; then echo 'Manifest exists; refusing duplicate submission' >&2; exit 1; fi
touch "$manifest"
for rep in xyt dbin; do
  b1check=$(sbatch --parsable "$dir/b1_long_train.sbatch" "$rep" 3072 check)
  controlcheck=$(sbatch --parsable "$dir/b1_control_train.sbatch" "$rep" 3072 baseline-smoke)
  echo "b1_scratch_check rep=$rep job=$b1check" | tee -a "$manifest"
  echo "control_scratch_check rep=$rep job=$controlcheck" | tee -a "$manifest"
  for seed in 3072 1 2; do
    train=$(sbatch --parsable --dependency="afterok:$b1check" "$dir/b1_long_train.sbatch" "$rep" "$seed" long)
    echo "b1_train rep=$rep seed=$seed job=$train" | tee -a "$manifest"
    eval=$(sbatch --parsable --dependency="afterok:$train" "$dir/b1_long_eval.sbatch" "$rep" "$seed" "$train" long)
    diag=$(sbatch --parsable --dependency="afterok:$eval" "$dir/b1_long_diagnostics.sbatch" "$rep" "$seed" "$train" long)
    echo "b1_eval rep=$rep seed=$seed job=$eval diag=$diag" | tee -a "$manifest"
    if [[ "$rep" == xyt && "$seed" == 3072 ]]; then xyt_b1=$train; fi
    train=$(sbatch --parsable --dependency="afterok:$controlcheck" "$dir/b1_control_train.sbatch" "$rep" "$seed" baseline)
    echo "control_train rep=$rep seed=$seed job=$train" | tee -a "$manifest"
    eval=$(sbatch --parsable --dependency="afterok:$train" "$dir/b1_control_eval.sbatch" "$rep" "$seed" "$train" baseline)
    diag=$(sbatch --parsable --dependency="afterok:$eval" "$dir/b1_control_diagnostics.sbatch" "$rep" "$seed" "$train" baseline)
    echo "control_eval rep=$rep seed=$seed job=$eval diag=$diag" | tee -a "$manifest"
    if [[ "$rep" == xyt && "$seed" == 3072 ]]; then xyt_control=$train; fi
  done
done
pilot=$(sbatch --parsable --dependency="afterok:$xyt_b1" "$dir/mp3d_turning_pilot.sbatch" \
 "b1rep_xyt_s3072_long_${xyt_b1}/weights_epoch_30.pt" 20)
echo "mp3d_b1_pilot job=$pilot" | tee -a "$manifest"
pilot=$(sbatch --parsable --dependency="afterok:$xyt_control" "$dir/mp3d_turning_pilot.sbatch" \
 "b1rep_xyt_s3072_baseline_${xyt_control}/weights_epoch_30.pt" 20)
echo "mp3d_control_pilot job=$pilot" | tee -a "$manifest"
