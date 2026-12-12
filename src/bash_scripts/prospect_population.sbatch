#!/bin/bash
#SBATCH --job-name=prospect_population
#SBATCH --partition=normal
#SBATCH --time=01:00:00        # 254 graphs x ~16s / 8 procs ~ 10 min, then cached
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=prospect_population_%j.out
#SBATCH --error=prospect_population_%j.err

# Submit from inside $SCRATCH/logs (see verifier_suite.sbatch):
#   mkdir -p $SCRATCH/logs && cd $SCRATCH/logs && sbatch <path-to-this-script>

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

python -W ignore::UserWarning /oak/stanford/groups/paragm/gautam/prospection/K2/src/prospect_population.py "$@"
