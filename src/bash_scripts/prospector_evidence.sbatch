#!/bin/bash
#SBATCH --job-name=prospector_evidence
#SBATCH --partition=normal
#SBATCH --time=02:00:00        # 1000 permutations (~3s each / 8 procs) + faithfulness fits + raw/cell_type loading
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=prospector_evidence_%j.out
#SBATCH --error=prospector_evidence_%j.err

# Submit from inside $SCRATCH/logs (see verifier_suite.sbatch):
#   mkdir -p $SCRATCH/logs && cd $SCRATCH/logs && sbatch <path-to-this-script>

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

python -W ignore::UserWarning /oak/stanford/groups/paragm/gautam/prospection/K2/src/prospector_evidence.py "$@"
