#!/bin/bash
set -euo pipefail
dir=/scratch/xf810/lewm_data/b1_geometry_audit
manifest="$dir/long_submission_manifest.txt"
if [[ -e "$manifest" ]]; then echo "Manifest exists; refusing duplicate submission" >&2; exit 1; fi
touch "$manifest"
for rep in xyt dbin; do
  for seed in 3072 1; do
    train=$(sbatch --parsable "$dir/b1_long_train.sbatch" "$rep" "$seed" long)
    echo "train rep=$rep seed=$seed job=$train" | tee -a "$manifest"
    eval=$(sbatch --parsable --dependency="afterok:$train" "$dir/b1_long_eval.sbatch" "$rep" "$seed" "$train" long)
    echo "eval rep=$rep seed=$seed job=$eval" | tee -a "$manifest"
    diag=$(sbatch --parsable --dependency="afterok:$eval" "$dir/b1_long_diagnostics.sbatch" "$rep" "$seed" "$train" long)
    echo "diagnose rep=$rep seed=$seed job=$diag" | tee -a "$manifest"
  done
done
