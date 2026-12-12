"""
One-off: merge 'concept' node labels onto the 145 class0-only c2s_graphs outputs.

class0_dir (for_ml/for_prospect_final) itself carries no 'concept' attribute, and the
historical dfGs_0.csv (Step5-CellExpression.ipynb's saved output of this same
computation) lacks a sample_id column to map rows back per-sample. So this recomputes
concept directly via construct_sprite + the trained k12 processor, exactly matching
Step5 cell 26's method (construct_sprite(G, proc, key_in="emb", key_out="concept")).

Only touches c2s_graphs/*.obj files that don't already have a "_joint_concept" name
(those came from class1_dir and already have real concept/salient) AND that already
exist (the embed_c2s_batch.py GPU job may still be writing others) -- safe to rerun
after that job progresses further or finishes.
"""
import glob
import os
import re
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

from utils import construct_sprite, deserialize, deserialize_model, serialize
import networkx as nx

CLASS0_DIR = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/for_ml/for_prospect_final"
)
CLASS1_DIR = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/prospected_final/k12r5fc_concept_overlay"
)
K12_PROCESSOR_PATH = (
    "/oak/stanford/groups/paragm/hazy_backup/code/gmachi/prospection/K2/notebooks"
    "/spatial-bio/outputs/gridsearch_results_final/k2processors/k12.processor"
)
GRAPHS_DIR = "/oak/stanford/groups/paragm/gautam/c2s_graphs"


def sample_id(path):
    return int(re.match(r"S(\d+)", os.path.basename(path)).group(1))


def main():
    class1_ids = {sample_id(p) for p in glob.glob(os.path.join(CLASS1_DIR, "*.obj"))}
    class0_only = {
        sample_id(p): p
        for p in glob.glob(os.path.join(CLASS0_DIR, "*.obj"))
        if sample_id(p) not in class1_ids
    }
    print(f"{len(class0_only)} class0-only samples to merge concept onto")

    proc = deserialize_model(K12_PROCESSOR_PATH)

    n_done, n_skipped_no_output = 0, 0
    for sid, class0_path in sorted(class0_only.items()):
        out_path = os.path.join(GRAPHS_DIR, os.path.basename(class0_path))
        if not os.path.exists(out_path):
            n_skipped_no_output += 1
            continue

        G0 = deserialize(class0_path)
        S = construct_sprite(G0, proc, key_in="emb", key_out="concept")
        concept_by_node = nx.get_node_attributes(S, "concept")

        G_out = deserialize(out_path)
        assert "c2s_emb" in next(iter(G_out.nodes(data=True)))[1], (
            f"sample {sid} c2s_graphs output missing c2s_emb -- wrong file?"
        )
        nx.set_node_attributes(G_out, concept_by_node, "concept")
        serialize(G_out, out_path)
        n_done += 1

    print(f"done: {n_done} merged, {n_skipped_no_output} skipped (c2s embedding not yet written)")


if __name__ == "__main__":
    main()
