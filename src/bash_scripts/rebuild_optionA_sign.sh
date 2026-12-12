#!/bin/bash
#SBATCH --job-name=optionA_sign
#SBATCH --partition=andrewg,normal,plevriti,owners
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/oak/stanford/groups/paragm/gautam/prospection/K2/src/bash_scripts/logs/%x_%j.out
#SBATCH --error=/oak/stanford/groups/paragm/gautam/prospection/K2/src/bash_scripts/logs/%x_%j.err
# Option A clean regeneration (idx 41, score > 0 salience + all 12 cell groups on sample-level split).
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
/oak/stanford/groups/paragm/gautam/envs/c2sentence/bin/python -W ignore \
    /oak/stanford/groups/paragm/gautam/prospection/K2/src/rebuild_optionA_sign.py
