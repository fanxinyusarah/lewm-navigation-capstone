#!/bin/bash
#SBATCH --job-name=lewm-scenes
#SBATCH --account=torch_pr_926_general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/yf2685/lewm-nav/logs/%x-%j.out
# Extract the matterport_mesh of the val scenes from the teammate's Scene-N1 archive (read-only) and convert to GLB.
#   sbatch nav/slurm/prep_scenes.sbatch            (default: the 7 val scenes)
#   SCENES="ARNzJeq3xxb" sbatch nav/slurm/prep_scenes.sbatch
set -eu
source /scratch/yf2685/lewm-nav/venv/bin/activate
cd "${SLURM_SUBMIT_DIR}"
ARCHIVE=/scratch/xf810/lewm_data/scene_n1_official/mp3d_n1.tar.gz
DST=/scratch/yf2685/lewm-nav/scenes
SCENES=${SCENES:-"ARNzJeq3xxb EU6Fwq7SyZv JmbYfDe2QKZ VLzqgDo317F YmJkqBEsHnH mJXqzFtmKg4 yqstnuAEVhm"}
mkdir -p $DST
PATS=(); for s in $SCENES; do PATS+=("mp3d_n1/$s/matterport_mesh/*"); done
date; echo "extracting: $SCENES"
pigz -dc -p 8 $ARCHIVE | tar -x -C $DST --wildcards "${PATS[@]}"
date
for s in $SCENES; do
  python nav/sim/convert_scene.py --scene-dir $DST/mp3d_n1/$s --out $DST/glb/$s.glb || echo "FAILED $s"
done
ls -la $DST/glb
