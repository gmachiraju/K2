#!/bin/bash
#SBATCH --job-name=within_concept
#SBATCH --partition=normal
#SBATCH --time=03:00:00        # graph loading dominates; 12 concepts x 5 folds = 60 small fits
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G              # job 49716941 peaked at 24G holding C2S-Gemma (2304d) for ~1.38M cells
#SBATCH --array=0-4            # one task per run_symmetric_saliency.SOURCES entry
#SBATCH --output=within_concept_%A_%a.out
#SBATCH --error=within_concept_%A_%a.err

# Needs only the graphs + C2S embeddings; --plot-only also needs outputs/prospect_neighbor_counts.pkl.
# Submit from $SCRATCH/logs:  sbatch <path-to-this-script>
# then combine: python run_within_concept.py --plot-only

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

python -W ignore::UserWarning /oak/stanford/groups/paragm/gautam/prospection/K2/src/run_within_concept.py \
    --source-index "$SLURM_ARRAY_TASK_ID" "$@"
