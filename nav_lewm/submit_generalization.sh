#!/bin/bash
# Submit exactly once; all GPU work depends on validated data and smoke.
set -euo pipefail
cd /scratch/xf810/nav/le-wm-nav-action
record=/scratch/xf810/lewm_runs/generalization_v2_submission.txt
if [ -e "$record" ]; then echo "Already submitted: $record" >&2; exit 2; fi
if [ -e /scratch/xf810/lewm_data/generalization_waypoint5_v2 ]; then
  echo 'Refusing duplicate data build; inspect existing data before resubmitting.' >&2; exit 2
fi
mkdir -p /scratch/xf810/lewm_runs
# A submission record is a generated artifact, not a source-file rewrite.
set -o noclobber
exec 3> "$record"
emit() { printf '%s\n' "$1"; printf '%s\n' "$1" >&3; }
data_job=$(sbatch --parsable nav_lewm/build_generalization.sbatch)
emit "data=$data_job"
smoke_job=$(sbatch --parsable --dependency=afterok:$data_job nav_lewm/generalization.sbatch continuous 3072 smoke)
emit "smoke=$smoke_job"
for seed in 3072 3073 3074; do
  action_job=$(sbatch --parsable --dependency=afterok:$smoke_job nav_lewm/generalization.sbatch continuous "$seed" formal)
  emit "waypoint_${seed}=$action_job"
  control_job=$(sbatch --parsable --dependency=afterok:$smoke_job nav_lewm/generalization.sbatch no_action "$seed" formal)
  emit "no_action_${seed}=$control_job"
  eval_job=$(sbatch --parsable --dependency=afterok:$action_job:$control_job nav_lewm/evaluate_generalization.sbatch "$seed")
  emit "eval_${seed}=$eval_job"
done
