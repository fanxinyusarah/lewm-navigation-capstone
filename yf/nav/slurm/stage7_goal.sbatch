#!/bin/bash
#SBATCH --job-name=lewm-s7goal
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=1-30
#SBATCH --output=/scratch/yf2685/lewm-nav/logs/%x-%A_%a.out
# Stage 7 (offline planning-cost check, no retraining): nav/eval_goal.py on the last epoch of each run in
# nav/slurm/stage7_runs.txt -> <run>/eval_goal/val_ep<k>.json. Existing outputs are skipped (safe to requeue).
# Smoke test first:  SMOKE=1 sbatch --array=1 --time=00:20:00 nav/slurm/stage7_goal.sbatch
# Full:              sbatch nav/slurm/stage7_goal.sbatch
# Then:              python nav/summarize_goal.py --runs /scratch/yf2685/lewm-nav/runs --out /scratch/yf2685/lewm-nav/reports/stage7

set -u
source /scratch/yf2685/lewm-nav/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
export NAVDP_H5_DIR=/scratch/yf2685/lewm-nav/h5 LEWM_RUN_ROOT=/scratch/yf2685/lewm-nav/runs HDF5_USE_FILE_LOCKING=FALSE

RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${RUNS:-nav/slurm/stage7_runs.txt}")
DIR="$LEWM_RUN_ROOT/$RUN"
W=$(ls "$DIR"/weights/weights_epoch_*.pt | sort -V | tail -1)
k=$(basename "$W" .pt | sed 's/weights_epoch_//')
echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname): $RUN epoch $k"

if [ "${SMOKE:-0}" = 1 ]; then
  python nav/eval_goal.py --run "$DIR" --weights "$W" --split val --max-k 8 --max-clips 256 --max-episodes 8 \
    --out "$DIR/eval_goal/smoke_val_ep${k}.json"
  exit $?
fi
out="$DIR/eval_goal/val_ep${k}.json"
[ -f "$out" ] && { echo "exists: $out"; exit 0; }
python nav/eval_goal.py --run "$DIR" --weights "$W" --split val --max-k 8 --max-clips 4000 --max-episodes 200 \
  --out "$out"
