#!/bin/bash
#SBATCH --job-name=config_spec
#SBATCH --partition=andrewg,normal,plevriti,owners
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-103%60
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Class specificity of every grid-search prospector configuration, one (K, r) pair per task (2026-12-10).
# CPU only. Neighborhood counts cached in $SCRATCH/k2_config_counts; results in outputs/config_specificity/.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence
python -W ignore /oak/stanford/groups/paragm/gautam/prospection/K2/src/config_specificity_scan.py \
    --pair-index "$SLURM_ARRAY_TASK_ID" --n-procs "$SLURM_CPUS_PER_TASK"
