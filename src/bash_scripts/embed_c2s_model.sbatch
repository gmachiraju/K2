#!/bin/bash
#SBATCH --job-name=embed_c2s_model
#SBATCH --partition=gpu            # not andrewg: its owner wants it CPU-only for us (2026-10-30)
#SBATCH --gpus=1
#SBATCH --time=2-00:00:00      # no throughput benchmark yet for 1B/2B: pythia-160m did ~150
                                # cells/s (~2.5h for 1.38M cells); these are ~6-16x larger.
                                # Per-sample skip-if-exists makes a timeout safe to resubmit.
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=embed_c2s_model_%j.out
#SBATCH --error=embed_c2s_model_%j.err

# One model per job. Required env vars (pass via --export):
#   C2S_MODEL  HF id, e.g. vandijklab/C2S-Scale-Pythia-1b-pt
#   C2S_NAME   short name, used for output/cache dirs, e.g. c2s-scale-1b
#   C2S_DIM    expected hidden size, e.g. 2048
# Submit from inside $SCRATCH/logs (see embed_c2s.sbatch):
#   sbatch --export=ALL,C2S_MODEL=...,C2S_NAME=...,C2S_DIM=... <path-to-this-script>
# Output: /oak/stanford/groups/paragm/gautam/c2s_embs/$C2S_NAME (slim graphs, attr c2s_emb), read by
#   run_verifier_suite.py --c2s-source "$C2S_NAME=/oak/stanford/groups/paragm/gautam/c2s_embs/$C2S_NAME:c2s_emb"
set -euo pipefail
: "${C2S_MODEL:?}" "${C2S_NAME:?}" "${C2S_DIM:?}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /oak/stanford/groups/paragm/gautam/envs/c2sentence

OUT=/oak/stanford/groups/paragm/gautam/c2s_embs/$C2S_NAME
COMMON=(
    --model-name-or-path "$C2S_MODEL" --expect-embed-dim "$C2S_DIM" --slim
    --model-cache-dir "$SCRATCH/c2s_model_cache"          # re-downloadable weights: scratch, not Oak
    --arrow-cache-dir "$SCRATCH/c2s_cache/$C2S_NAME"      # per-model: arrow names collide otherwise
)
SCRIPT=/oak/stanford/groups/paragm/gautam/prospection/K2/src/embed_c2s_batch.py

# Small representative test first (2 samples x 20 cells: load, dim check, slim write, readback).
python "$SCRIPT" "${COMMON[@]}" "$@" --smoke-test --graphs-out-dir "$SCRATCH/c2s_embs_smoketest/$C2S_NAME" --overwrite
python "$SCRIPT" "${COMMON[@]}" "$@" --graphs-out-dir "$OUT"  # "$@": e.g. --feature-filter top --top-features ... --feature-tag ...
