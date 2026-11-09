#!/bin/bash
#SBATCH --job-name=lewm-s6ep
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=1-6
#SBATCH --output=/scratch/yf2685/lewm-nav/logs/%x-%A_%a.out
# Stage 6 (convergence + representation check, no retraining): evaluate every saved epoch of one run
# (one line of nav/slurm/stage6_runs.txt per array task) on val and on a train subset.
# Outputs <run>/eval_epochs/{val,train}_ep<k>.json; already existing files are skipped (safe to requeue).
# Submit from the repo root:  sbatch nav/slurm/stage6_epochs.sbatch
# Then:  python nav/summarize_epochs.py --runs /scratch/yf2685/lewm-nav/runs --out /scratch/yf2685/lewm-nav/reports/stage6

set -u
source /scratch/yf2685/lewm-nav/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
export NAVDP_H5_DIR=/scratch/yf2685/lewm-nav/h5 LEWM_RUN_ROOT=/scratch/yf2685/lewm-nav/runs HDF5_USE_FILE_LOCKING=FALSE

RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${RUNS:-nav/slurm/stage6_runs.txt}")
DIR="$LEWM_RUN_ROOT/$RUN"
echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname): $RUN"
for w in $(ls "$DIR"/weights/weights_epoch_*.pt | sort -V); do
  k=$(basename "$w" .pt | sed 's/weights_epoch_//')
  for split in val train; do
    out="$DIR/eval_epochs/${split}_ep${k}.json"
    [ -f "$out" ] && continue
    clips=5000; [ "$split" = val ] && clips=10000  # probe R^2 needs >> 384 fit samples on val
    python nav/eval_latent.py --run "$DIR" --weights "$w" --split "$split" --max-k 8 --max-clips $clips \
      --out "$out" || exit 1
  done
done
