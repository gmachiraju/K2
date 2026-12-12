#!/bin/bash
#SBATCH --job-name=embed_c2s_bench
#SBATCH --partition=andrewg
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/users/gmachi/c2s_verify/bench.out
#SBATCH --error=/scratch/users/gmachi/c2s_verify/bench.err

time /oak/stanford/groups/paragm/gautam/envs/c2sentence/bin/python -u \
    /oak/stanford/groups/paragm/gautam/prospection/K2/src/embed_c2s_batch.py \
    --sample-limit 1 \
    --graphs-out-dir /scratch/users/gmachi/c2s_gputest \
    --overwrite
