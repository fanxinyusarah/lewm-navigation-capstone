#!/bin/bash
# Add only the missing A0/A1 representations; preserve v2 A3/no-action results.
set -euo pipefail
cd /scratch/xf810/nav/le-wm-nav-action
record=/scratch/xf810/lewm_runs/aligned_actions_v2_submission.txt
test -f /scratch/xf810/lewm_data/generalization_waypoint5_v2/READY.json
if [ -e "$record" ] || [ -e /scratch/xf810/lewm_data/generalization_v2_aligned_actions ]; then
  echo 'Existing aligned-action submission/data; inspect rather than overwrite.' >&2
  exit 2
fi
for seed in 3072 3073 3074; do
  for condition in continuous discrete; do
    if [ -e "/scratch/xf810/lewm_runs/checkpoints/lewm_genv2_seq_formal_${condition}_s${seed}" ]; then
      echo 'Existing aligned-action model; refusing duplicate submission.' >&2; exit 2
    fi
  done
done
set -o noclobber
exec 3> "$record"
emit() { printf '%s\n' "$1"; printf '%s\n' "$1" >&3; }
data_job=$(sbatch --parsable nav_lewm/build_aligned_actions.sbatch)
emit "data=$data_job"
smoke_c=$(sbatch --parsable --dependency=afterok:$data_job nav_lewm/aligned_actions.sbatch continuous 3072 smoke)
emit "smoke_continuous=$smoke_c"
smoke_d=$(sbatch --parsable --dependency=afterok:$data_job nav_lewm/aligned_actions.sbatch discrete 3072 smoke)
emit "smoke_discrete=$smoke_d"
for seed in 3072 3073 3074; do
  cont=$(sbatch --parsable --dependency=afterok:$smoke_c:$smoke_d nav_lewm/aligned_actions.sbatch continuous "$seed" formal)
  emit "continuous_${seed}=$cont"
  disc=$(sbatch --parsable --dependency=afterok:$smoke_c:$smoke_d nav_lewm/aligned_actions.sbatch discrete "$seed" formal)
  emit "discrete_${seed}=$disc"
  eval_job=$(sbatch --parsable --dependency=afterok:$cont:$disc nav_lewm/evaluate_aligned_actions.sbatch "$seed")
  emit "eval_${seed}=$eval_job"
done
