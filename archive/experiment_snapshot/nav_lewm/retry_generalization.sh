#!/bin/bash
# Reuse validated v2 data; preserve the earlier failed run and submission record.
set -euo pipefail
cd /scratch/xf810/nav/le-wm-nav-action
record=/scratch/xf810/lewm_runs/generalization_v2_loggingfix1_submission.txt
test -f /scratch/xf810/lewm_data/generalization_waypoint5_v2/READY.json
if [ -e "$record" ]; then echo "Already submitted: $record" >&2; exit 2; fi
for seed in 3072 3073 3074; do
  for condition in continuous no_action; do
    if [ -e "/scratch/xf810/lewm_runs/checkpoints/lewm_genv2_formal_${condition}_s${seed}" ]; then
      echo 'Formal model already exists; inspect before retrying.' >&2; exit 2
    fi
  done
done
set -o noclobber
exec 3> "$record"
emit() { printf '%s\n' "$1"; printf '%s\n' "$1" >&3; }
emit 'data=reused validated generalization_waypoint5_v2 (20714255)'
smoke_job=$(sbatch --parsable nav_lewm/generalization.sbatch continuous 3072 smoke_logfix1)
emit "smoke=$smoke_job"
for seed in 3072 3073 3074; do
  action_job=$(sbatch --parsable --dependency=afterok:$smoke_job nav_lewm/generalization.sbatch continuous "$seed" formal)
  emit "waypoint_${seed}=$action_job"
  control_job=$(sbatch --parsable --dependency=afterok:$smoke_job nav_lewm/generalization.sbatch no_action "$seed" formal)
  emit "no_action_${seed}=$control_job"
  eval_job=$(sbatch --parsable --dependency=afterok:$action_job:$control_job nav_lewm/evaluate_generalization.sbatch "$seed")
  emit "eval_${seed}=$eval_job"
done
