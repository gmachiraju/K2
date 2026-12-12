#!/bin/bash
# Array 0-5: annotate (LuCA atlas) + apply (our cells) for the mixed token SAEs. 2026-11-27.
# task -> (size, format): 0-2 = 8192/32768/131072 A-mix, 3-5 = same B-mix.
set -euo pipefail
SIZES=(8192 32768 131072 8192 32768 131072)
RUNS=(_mixA _mixA _mixA _mixB _mixB _mixB)
L=${SIZES[$SLURM_ARRAY_TASK_ID]}; R=${RUNS[$SLURM_ARRAY_TASK_ID]}
if [ "$R" = _mixA ]; then TAG=nophospho; MT=none; else TAG=nophospho-zpos; MT=zpos; fi
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
nvidia-smi --query-gpu=name,memory.total --format=csv
S=/oak/stanford/groups/paragm/gautam/prospection/K2/src/pythia_token_sae.py
MARKERS=AKT,AMPHIREGULIN,BETA_CATENIN,BETA_TUBULIN,CA9,CK5,CK7,CMET,CYCLIN_B,ECAD,EGFR,ERK,HER2,IGF1R,NAKATPASE,P21,P4EBP1,PANKERATIN,PGSK3BETA,PHISTONEH3,PTEN,RRM1,S6,STAT3,VGFR2
echo "latents $L run $R tag $TAG transform $MT"
python -W ignore $S annotate --latents $L --run $R --batch 128 --annot-cells 50000
python -W ignore $S apply --latents $L --run $R --tag $TAG --batch 64 --top-features $MARKERS --marker-transform $MT
