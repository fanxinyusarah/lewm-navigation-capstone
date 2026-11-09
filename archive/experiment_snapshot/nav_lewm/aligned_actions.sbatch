#!/bin/bash
#SBATCH --job-name=lewm-aligned-actions
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/xf810/nav/le-wm-nav-action/logs/lewm-aligned-actions-%j.out
set -euo pipefail
condition="${1:?continuous or discrete}"
seed="${2:?seed required}"
mode="${3:-formal}"
case "$condition" in
  continuous) model_args=() ;;
  discrete) model_args=(model=lewm_discrete_tokens) ;;
  *) exit 2 ;;
esac
case "$seed" in ''|*[!0-9]*) exit 2 ;; esac
case "$mode" in formal|smoke) ;; *) exit 2 ;; esac
repo=/scratch/xf810/nav/le-wm-nav-action
data=/scratch/xf810/lewm_data/generalization_v2_aligned_actions
test -f "$data/READY.json"
export STABLEWM_HOME=/scratch/xf810/lewm_runs
export PYTHONPATH="$repo:/scratch/xf810/lewm_hdf5plugin${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
export WANDB_DIR=/scratch/xf810/lewm_runs/wandb
mkdir -p "$WANDB_DIR"
cd "$repo"
epochs=10; batches=50; validation=10
if [ "$mode" = smoke ]; then epochs=1; batches=2; validation=1; fi
/scratch/xf810/envs/lewm310/bin/python train_nav.py \
  "data=nav_${condition}" "${model_args[@]}" \
  "data.dataset.name=$data/${condition}_train.h5" \
  "data.validation_dataset.name=$data/${condition}_seen_val.h5" \
  data.dataset.frameskip=1 data.validation_dataset.frameskip=1 \
  output_model_name="lewm_genv2_seq_${mode}_${condition}_s${seed}" \
  subdir="genv2_seq_${mode}_${condition}_s${seed}_${SLURM_JOB_ID}" \
  seed="$seed" num_preds=1 trainer.max_epochs="$epochs" \
  +trainer.limit_train_batches="$batches" +trainer.limit_val_batches="$validation" \
  +trainer.log_every_n_steps=1 loader.batch_size=32 loader.num_workers=6 \
  loader.persistent_workers=true loader.pin_memory=true loader.prefetch_factor=2 \
  wandb.enabled=true wandb.config.entity=null wandb.config.project=fxy-capstone-lewm \
  +wandb.config.mode=offline
if [ "$mode" = smoke ]; then
  /scratch/xf810/envs/lewm310/bin/python nav_lewm/evaluate_generalization.py \
    --seed "$seed" --conditions "$condition" --data-root "$data" --data-stem '{condition}' \
    --model-prefix lewm_genv2_seq_smoke --epoch 1 --max-batches 1 \
    --output "/scratch/xf810/lewm_runs/diagnostics/aligned_action_smoke_${condition}_${SLURM_JOB_ID}.json"
fi
