#!/bin/bash
# Submit once only. Each phase is gated on success of its prerequisites.
set -euo pipefail
scripts=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
manifest="$scripts/submission_manifest.txt"
( set -o noclobber; : > "$manifest" ) || { echo "manifest already exists; inspect before retry" >&2; exit 1; }
record() { echo "$*" | tee -a "$manifest"; }
pre=$(sbatch --parsable "$scripts/b1_rep_build.sbatch" preflight)
record "preflight=$pre"
build=$(sbatch --parsable --dependency="afterok:$pre" "$scripts/b1_rep_build.sbatch" full)
record "build=$build"
eval_smokes=()
for rep in xy xyt xysc disc dbin concat; do
  tr=$(sbatch --parsable --dependency="afterok:$build" "$scripts/b1_rep_train.sbatch" "$rep" 3072 smoke)
  record "train_smoke rep=$rep job=$tr"
  ev=$(sbatch --parsable --dependency="afterok:$tr" "$scripts/b1_rep_eval.sbatch" "$rep" 3072 "$tr" smoke)
  record "eval_smoke rep=$rep job=$ev"
  eval_smokes+=("$ev")
done
all_smokes=$(IFS=:; echo "${eval_smokes[*]}")
for rep in xy xyt xysc disc dbin concat; do
  for seed in 3072 1 2; do
    tr=$(sbatch --parsable --dependency="afterok:$all_smokes" "$scripts/b1_rep_train.sbatch" "$rep" "$seed" full)
    record "train rep=$rep seed=$seed job=$tr"
    ev=$(sbatch --parsable --dependency="afterok:$tr" "$scripts/b1_rep_eval.sbatch" "$rep" "$seed" "$tr" full)
    record "eval rep=$rep seed=$seed job=$ev"
  done
done
record done
