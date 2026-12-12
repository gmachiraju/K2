#!/bin/bash
#SBATCH --job-name=embed_c2s
#SBATCH --partition=andrewg
#SBATCH --gpus=1
#SBATCH --time=06:00:00        # benchmarked ~150 cells/sec/GPU steady-state on andrewg
                                # (5-sample test, job 42290314) -> ~2.5-3h for all
                                # 1,375,266 cells; budgeted ~2x for safety margin.
                                # Per-sample checkpointing (skip-if-exists) makes a
                                # timeout safe to just resubmit -- no lost work.
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=embed_c2s_%j.out
#SBATCH --error=embed_c2s_%j.err

# Submit from inside $SCRATCH/logs so these relative --output/--error paths land on
# scratch (Slurm parses #SBATCH before any shell runs, so $SCRATCH can't be expanded
# here directly):
#   mkdir -p $SCRATCH/logs && cd $SCRATCH/logs && sbatch <path-to-this-script>

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

python /oak/stanford/groups/paragm/gautam/prospection/K2/src/embed_c2s_batch.py \
    --feature-filter all
