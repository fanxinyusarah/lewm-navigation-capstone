#!/bin/bash
set -euo pipefail
d=/scratch/xf810/lewm_data/navdp_mp3d_stride_study/b1_reps_scripts
source_manifest="$d/submission_manifest.txt"
out="$d/diagnostic_manifest.txt"
grep -qx done "$source_manifest"
(set -o noclobber; : > "$out") || { echo 'diagnostic manifest exists; inspect before retry' >&2; exit 1; }
record() { echo "$*" | tee -a "$out"; }
find_job() {
  awk -v typ="$1" -v rep="$2" -v seed="$3" '
    $1==typ && $2=="rep="rep && (seed=="" || $3=="seed="seed) {
      for (i=1;i<=NF;i++) if ($i ~ /^job=/) {sub(/^job=/,"",$i); print $i; exit}
    }' "$source_manifest"
}
smoke_train=$(find_job train_smoke xyt '')
smoke_eval=$(find_job eval_smoke xyt '')
test -n "$smoke_train" && test -n "$smoke_eval"
smoke=$(sbatch --parsable --dependency="afterok:$smoke_eval" "$d/diagnose_b1_rep.sbatch" xyt 3072 "$smoke_train" smoke)
record "smoke=$smoke"
for rep in xy xyt xysc disc dbin concat; do
  for seed in 3072 1 2; do
    tr=$(find_job train "$rep" "$seed")
    ev=$(find_job eval "$rep" "$seed")
    test -n "$tr" && test -n "$ev"
    job=$(sbatch --parsable --dependency="afterok:$smoke:$ev" "$d/diagnose_b1_rep.sbatch" "$rep" "$seed" "$tr" full)
    record "diagnose rep=$rep seed=$seed job=$job"
  done
done
record done
