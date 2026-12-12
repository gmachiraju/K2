#!/bin/bash
#SBATCH --job-name=cellsae_train
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# Cell-level SAEs (TODO 21), one format per job: FMT=A|B. atlas / ours / mixed x 8192, 32768; annotate + apply. 2026-11-29.
# Training data held fp16 on the GPU: peak ~8-9 GB (mixed, 32k latents), so any gpu-partition GPU (>= 11 GB) works.
set -euo pipefail
: "${FMT:?}"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
nvidia-smi --query-gpu=name,memory.total --format=csv
python -W ignore /oak/stanford/groups/paragm/gautam/prospection/K2/src/pythia_cell_sae.py --fmt $FMT
