#!/bin/bash
# Source before importing training libraries: their default cache is under HOME.
set -euo pipefail
export SPT_CACHE_DIR=/scratch/xf810/lewm_cache/stable_pretraining
export XDG_CACHE_HOME=/scratch/xf810/lewm_cache/xdg
export HF_HOME=/scratch/xf810/.huggingface
export TORCH_HOME=/scratch/xf810/lewm_cache/torch
export MPLCONFIGDIR=/scratch/xf810/lewm_cache/matplotlib
export WANDB_DIR=/scratch/xf810/lewm_cache/wandb
export TMPDIR="/scratch/xf810/lewm_cache/tmp/${SLURM_JOB_ID:-interactive}"
mkdir -p "$SPT_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" "$WANDB_DIR" "$TMPDIR"
