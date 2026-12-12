#!/bin/bash
#SBATCH --job-name=tsae_feat_all
#SBATCH --partition=andrewg,normal
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# token_sae_features.py for all 10 token SAEs (atlas-only panel 8k / full 32k, mixed 8k/32k/131k; A and B), one after
# another. 2026-11-29: adds r_<feature>, auroc_tr_g<g>, atlas_frac and origin (shared / ours-only) to _latents.csv.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
S=/oak/stanford/groups/paragm/gautam/prospection/K2/src/token_sae_features.py
for spec in "8192 _panel" "32768 ''" "8192 _mixA" "32768 _mixA" "131072 _mixA" "8192 _mixB" "32768 _mixB" "131072 _mixB"; do
  eval set -- $spec; L=$1; R=$2
  case $R in _mixA) TAGS=nophospho;; _mixB) TAGS=nophospho-zpos;; *) TAGS="nophospho nophospho-zpos";; esac
  for T in $TAGS; do
    echo "=== $L$R $T $(date +%T)"
    python -W ignore $S --latents $L --run "$R" --tag $T
  done
done
