#!/bin/bash
#SBATCH --job-name=own-multistep-predictor
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/own-multistep-predictor-%j.out
set -euo pipefail
source /scratch/xf810/lewm_data/b1_geometry_audit/scratch_env.sh
repo=/scratch/xf810/nav/le-wm-nav-action
export PYTHONPATH="/scratch/xf810/lewm_data/b1_geometry_audit:$repo:/scratch/xf810/lewm_hdf5plugin"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export MAGNUM_LOG=quiet
export VALIDATION_SCENE="${SCENE:-JF19kD82Mey}"
cd "$repo"
/scratch/xf810/envs/lewm310/bin/python -u \
    /scratch/xf810/lewm_data/own_calibration_20261114/paired_horizon_multistep_predictor_diagnosis.py \
    --epochs 3 10 --diagnose-predictor --episodes "${EPISODES:-1}" \
    --output "$STABLEWM_HOME/diagnostics/own_multistep_predictor_${SLURM_JOB_ID}.json"
