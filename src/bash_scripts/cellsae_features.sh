#!/bin/bash
#SBATCH --job-name=cellsae_feat
#SBATCH --partition=andrewg,normal
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# token_sae_features.py --prefix pythia_cell_sae for the 6 cell-level SAEs of one format (FMT=A|B). 2026-11-29.
set -euo pipefail
: "${FMT:?}"
if [ "$FMT" = A ]; then TAG=nophospho; else TAG=nophospho-zpos; fi
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
for D in atlas ours mixed; do for L in 8192 32768; do
  echo "=== $L _cell$D$FMT $(date +%T)"
  python -W ignore /oak/stanford/groups/paragm/gautam/prospection/K2/src/token_sae_features.py --prefix pythia_cell_sae \
    --latents $L --run _cell$D$FMT --tag $TAG
done; done
