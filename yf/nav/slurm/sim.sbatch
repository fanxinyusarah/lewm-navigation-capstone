#!/bin/bash
#SBATCH --job-name=lewm-sim
#SBATCH --account=torch_pr_926_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/yf2685/lewm-nav/logs/%x-%j.out
# Simulator experiments (the LeWM process runs here; it spawns the Habitat bridge in $HABITAT_PYTHON).
#   STEP=check   SCENE=ARNzJeq3xxb GLB=<path.glb> [NAVMESH=...]            sbatch nav/slurm/sim.sbatch
#   STEP=branch  [SCENE=... GLB=...] [EPISODES=100] [HORIZON=3] [METRIC=cos] [RUNS=nav/slurm/stage6_runs.txt]
#                sbatch --array=1-7 nav/slurm/sim.sbatch     (array: the 7 val scenes, GLBs from prep_scenes.sbatch)
set -u
source /scratch/yf2685/lewm-nav/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
export NAVDP_H5_DIR=/scratch/yf2685/lewm-nav/h5 HDF5_USE_FILE_LOCKING=FALSE
export HABITAT_PYTHON=${HABITAT_PYTHON:-/scratch/xf810/envs/memnav-habitat-py39/bin/python}
R=/scratch/yf2685/lewm-nav/runs
OUT=/scratch/yf2685/lewm-nav/reports/sim
NAV=${NAVMESH:+--navmesh $NAVMESH}
VAL_SCENES=(ARNzJeq3xxb EU6Fwq7SyZv JmbYfDe2QKZ VLzqgDo317F YmJkqBEsHnH mJXqzFtmKg4 yqstnuAEVhm)
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -z "${SCENE:-}" ]; then SCENE=${VAL_SCENES[$((SLURM_ARRAY_TASK_ID - 1))]}; fi
SCENE=${SCENE:-none}; GLB=${GLB:-/scratch/yf2685/lewm-nav/scenes/glb/$SCENE.glb}
COLOR=${COLOR:-$OUT/colormap_JF19kD82Mey.json}
case $STEP in
  check)
    python nav/sim/check_render.py --run $R/s5inv_xysc_fs8_h3_w1_seed3072 --scene "$SCENE" --glb "$GLB" $NAV \
      ${H5:+--h5 $H5} ${CHECK_ARGS:-} --out $OUT/check_render_$SCENE${TAG:-} ;;
  branch)
    mapfile -t RUN_NAMES < <(grep -v '^\s*$' ${RUNS:-nav/slurm/stage6_runs.txt})
    python nav/sim/branch_rank.py --glb "$GLB" $NAV --episodes ${EPISODES:-100} --horizon ${HORIZON:-3} \
      --runs "${RUN_NAMES[@]/#/$R/}" --color "$COLOR" --metric ${METRIC:-cos} --seed ${SEED:-0} ${BRANCH_ARGS:-} ${BRIDGE_ARGS:+--bridge-args $BRIDGE_ARGS} \
      --out $OUT/branch/${SCENE}_k${HORIZON:-3}_${METRIC:-cos}${TAG:-}.json ;;
  calib)  # per-run self-stop threshold, on the train scene only
    mapfile -t RUN_NAMES < <(grep -v '^\s*$' ${RUNS:-nav/slurm/stage6_runs.txt})
    D=/scratch/xf810/lewm_data/mp3d_validation_provisional/JF19kD82Mey
    python nav/sim/mpc.py --calibrate --runs "${RUN_NAMES[@]/#/$R/}" --glb $D/JF19kD82Mey_raw.glb \
      --navmesh $D/JF19kD82Mey_raw.navmesh --color "$COLOR" --bins 1 2 2 4 --episodes-per-bin ${EPISODES:-15} \
      --seed 100 ${MPC_ARGS:-} --out $OUT/mpc/tau${TAG:-}.json ;;
  mpc)
    mapfile -t RUN_NAMES < <(grep -v '^\s*$' ${RUNS:-nav/slurm/stage6_runs.txt})
    python nav/sim/mpc.py --runs "${RUN_NAMES[@]/#/$R/}" --glb "$GLB" $NAV --color "$COLOR" \
      --tau $OUT/mpc/tau${TAG:-}.json --episodes-per-bin ${EPISODES:-20} --seed ${SEED:-0} ${MPC_ARGS:-} \
      --out $OUT/mpc/${SCENE}${TAG:-}.json ;;
  *) echo "unknown STEP=$STEP"; exit 1 ;;
esac
