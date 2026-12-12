#!/bin/bash
# Array 0-5 (aftercorr on mixsae_annot_apply): token_sae_features.py per mixed SAE. 2026-11-27.
set -euo pipefail
SIZES=(8192 32768 131072 8192 32768 131072)
RUNS=(_mixA _mixA _mixA _mixB _mixB _mixB)
L=${SIZES[$SLURM_ARRAY_TASK_ID]}; R=${RUNS[$SLURM_ARRAY_TASK_ID]}
if [ "$R" = _mixA ]; then TAG=nophospho; else TAG=nophospho-zpos; fi
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
python -W ignore /oak/stanford/groups/paragm/gautam/prospection/K2/src/token_sae_features.py --latents $L --run $R --tag $TAG
