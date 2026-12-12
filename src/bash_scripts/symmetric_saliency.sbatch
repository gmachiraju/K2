#!/bin/bash
#SBATCH --job-name=symmetric_saliency
#SBATCH --partition=normal
#SBATCH --time=08:00:00        # per source: 5 folds x 10 variants x 2 arms = 100 elasticnet fits (~1 min each
                                # on 2304d, job 49716941) + per-fold pooling
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G              # job 49716941 peaked at 24G holding C2S-Gemma (2304d) for ~1.38M cells
#SBATCH --array=0-4            # one task per SOURCES entry in run_symmetric_saliency.py
#SBATCH --output=symmetric_saliency_%A_%a.out
#SBATCH --error=symmetric_saliency_%A_%a.err

# Needs outputs/prospect_neighbor_counts.pkl (prospect_population.sbatch). Submit from $SCRATCH/logs:
#   sbatch --dependency=afterok:<counts job> <path-to-this-script>
# then combine: python run_symmetric_saliency.py --plot-only

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

python -W ignore::UserWarning /oak/stanford/groups/paragm/gautam/prospection/K2/src/run_symmetric_saliency.py \
    --source-index "$SLURM_ARRAY_TASK_ID" "$@"
