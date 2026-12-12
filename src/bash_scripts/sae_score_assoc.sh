#!/bin/bash
#SBATCH --job-name=sae_score_assoc
#SBATCH --partition=andrewg,normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# sae_score_assoc.py on the token panel 8k SAE applied to format A and B sentences (Fig. 6C). 2026-12-09.
# (cell LuCA A 8k was run interactively: outputs/cell_sae_8192_cellatlasA_nophospho_score_assoc.csv)
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
S=/oak/stanford/groups/paragm/gautam/prospection/K2/src/sae_score_assoc.py
python -W ignore $S --latents 8192 --run _panel --tag nophospho --highlight 1090,4945,6373,2403
python -W ignore $S --latents 8192 --run _panel --tag nophospho-zpos --highlight 3807,3394,4603,6945,6982
