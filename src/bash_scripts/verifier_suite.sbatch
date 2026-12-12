#!/bin/bash
#SBATCH --job-name=verifier_suite
#SBATCH --partition=normal
#SBATCH --time=10:00:00        # ~6 min label-free prospecting (254 graphs x ~11s / 8 procs)
                                # + attr loading + CV runs; 63 runs took 1h20 (job 49533818), 3 C2S sources + null-concept ~180
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G              # raw + emb(512d) + c2s_emb(768d) for ~1.38M cells; peak 23G (job 49533818), C2S-Scale dims up to 2304
#SBATCH --output=verifier_suite_%j.out
#SBATCH --error=verifier_suite_%j.err

# Submit from inside $SCRATCH/logs (see embed_c2s.sbatch):
#   mkdir -p $SCRATCH/logs && cd $SCRATCH/logs && sbatch <path-to-this-script>

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

python -W ignore::UserWarning /oak/stanford/groups/paragm/gautam/prospection/K2/src/run_verifier_suite.py "$@"
