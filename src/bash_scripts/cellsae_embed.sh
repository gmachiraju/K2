#!/bin/bash
#SBATCH --job-name=cellsae_embed
#SBATCH --partition=gpu,owners
#SBATCH --requeue
#SBATCH -G 1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
# Batch-independent last-layer Pythia cell embeddings for the cell-level SAEs (TODO 21). 2026-11-29.
# Array task -> (data, format): 0 atlas A, 1 atlas B, 2 ours A, 3 ours B. A = raw-ranked panel sentences (tag nophospho),
# B = z-scored, above-mean markers (tag nophospho-zpos), as the mixed token SAEs. SMOKE=1 (no array): 2k cells of atlas A
# and ours B, then deletes those outputs.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
nvidia-smi --query-gpu=name,memory.total --format=csv
S=/oak/stanford/groups/paragm/gautam/prospection/K2/src/pythia_token_sae.py
MARKERS=AKT,AMPHIREGULIN,BETA_CATENIN,BETA_TUBULIN,CA9,CK5,CK7,CMET,CYCLIN_B,ECAD,EGFR,ERK,HER2,IGF1R,NAKATPASE,P21,P4EBP1,PANKERATIN,PGSK3BETA,PHISTONEH3,PTEN,RRM1,S6,STAT3,VGFR2
run() {  # data format [extra args]
  if [ "$2" = A ]; then T=nophospho; MT=none; B=256; else T=nophospho-zpos; MT=zpos; B=256; fi
  [ "$1" = ours ] && B=64
  python -W ignore $S embed --layer 12 --data $1 --tag $T --marker-transform $MT --top-features $MARKERS --batch $B "${@:3}"
}
if [ "${SMOKE:-0}" = 1 ]; then
  run atlas A --max-cells 2000; run ours B --max-cells 2000
  rm /oak/stanford/groups/paragm/gautam/c2s_embs/pythia_cell_L12_{atlas_nophospho,ours_nophospho-zpos}_smoke.npz
  echo SMOKE OK; exit 0
fi
DATA=(atlas atlas ours ours); FMT=(A B A B)
run ${DATA[$SLURM_ARRAY_TASK_ID]} ${FMT[$SLURM_ARRAY_TASK_ID]}
