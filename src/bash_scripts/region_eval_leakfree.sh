#!/bin/bash
#SBATCH --job-name=region_eval_lf
#SBATCH --partition=andrewg,normal,plevriti,owners
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/oak/stanford/groups/paragm/gautam/prospection/K2/src/bash_scripts/logs/%x_%j.out
#SBATCH --error=/oak/stanford/groups/paragm/gautam/prospection/K2/src/bash_scripts/logs/%x_%j.err
# Stage 2 leak-free region evaluation (Fixes 1, 2, 5) + score > 0 compactness comparison across Pareto finalists.
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
/oak/stanford/groups/paragm/gautam/envs/c2sentence/bin/python -W ignore \
    /oak/stanford/groups/paragm/gautam/prospection/K2/src/region_eval_leakfree.py
