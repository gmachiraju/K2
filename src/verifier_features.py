"""
Shared feature-extraction backend for the verifier model suite (run_verifier_suite.py):
loading arbitrary per-cell node attributes (raw/emb/c2s_emb) from c2s_graphs/, and the
weighted group-centroid spatial pooling documented in docs/Verifiers.md.
"""
import glob
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import networkx as nx
import numpy as np
import pandas as pd

from c2s_process import salient_hybrid_keep_mask
from utils import deserialize, deserialize_model


def load_node_attr(graphs_dir, attr):
    """
    Reads a single node attribute (e.g. "raw", "emb", "c2s_emb") straight out of
    every sample graph in graphs_dir. Returns (values, obs) row-aligned the same
    way build_c2s_anndata's .obs is, with sample_id/node/is_salient/concept columns so
    pool_sample_embeddings and compute_patient_concept_features work unmodified
    regardless of which attribute was loaded.
    """
    import c2s_process as c2sp

    if graphs_dir.endswith(".npz"):  # clean Pythia cell embeddings (pythia_token_sae.py embed), keyed by sample/node
        _, obs = load_node_attr("/oak/stanford/groups/paragm/gautam/c2s_graphs", "raw")
        z = np.load(graphs_dir)
        row = pd.Series(np.arange(len(z["node"])), index=pd.MultiIndex.from_arrays([z["sample_id"], z["node"]]))
        idx = row.reindex(pd.MultiIndex.from_frame(obs[["sample_id", "node"]]))
        assert not idx.isna().any(), f"{idx.isna().sum()} graph cells missing from {graphs_dir}"
        values = z["emb"][idx.to_numpy(int)].astype(np.float32)
        assert not np.isnan(values).any(), "cells without an embedding (no expressed marker)"
        return values, obs

    rows, sample_ids, node_col, is_salient_col, concept_col = [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(graphs_dir, "*.obj"))):
        sample_id = c2sp._sample_id_from_path(path)
        G = deserialize(path)
        salient_mask = c2sp.get_salient_mask(G)
        attr_by_node = nx.get_node_attributes(G, attr)
        concept_by_node = nx.get_node_attributes(G, "concept")
        for node, value in attr_by_node.items():
            rows.append(value)
            sample_ids.append(sample_id)
            node_col.append(node)
            is_salient_col.append(salient_mask[node])
            concept_col.append(concept_by_node.get(node))

    values = np.stack(rows)
    obs = pd.DataFrame(
        {"sample_id": sample_ids, "node": node_col, "is_salient": is_salient_col, "concept": concept_col}
    )
    return values, obs


def load_sprite_weights(k2model_path, n_concepts=12):
    """
    Loads a trained K2Model and derives a per-concept "sprite weight" from its fitted
    prospector kernel (w_hgraph). Most of the kernel's discriminative signal lives in
    the pairwise/self-loop edges (w_hgraph is a complete graph over the 12 concepts --
    skip-bigram co-occurrence weights fit alongside the unary n_weight), not the unary
    term alone -- confirmed empirically: for the k12_r5 model this repo uses, 10 of 12
    n_weight values are exactly zero, while the edge matrix shows a clear block
    structure (concepts enriched toward each class). So weight_c = n_weight_c + the sum
    of every edge weight incident to c (its self-loop once, plus all 11 cross-concept
    edges) -- a static per-concept scalar collapsing the full kernel, independent of
    any individual cell's actual local neighborhood (see docs/Verifiers.md for the
    fuller per-cell alternative via K2Model.prospect(), not used here).

    See docs/Verifiers.md for provenance: this is a log2fc-based inferential kernel,
    fit on the same label_dict target used everywhere else in this pipeline -- weights
    can be negative or zero.
    """
    model = deserialize_model(k2model_path)
    G = model.w_hgraph
    weights = {}
    for c in range(n_concepts):
        total = G.nodes[c]["n_weight"]
        for neighbor in range(n_concepts):
            edge = (c, neighbor) if G.has_edge(c, neighbor) else (neighbor, c)
            if G.has_edge(*edge):
                total += G.edges[edge]["e_weight"]
        weights[c] = total
    return weights


def compute_patient_concept_features(
    values, obs, cell_filter="all", centroid_scope="per_patient", sprite_weights=None, n_concepts=12,
    cell_weights=None,
):
    """
    One weighted group-centroid feature vector per sample: for each concept
    cluster the sample has cells in, compute a centroid (mean `values` vector)
    either per-patient (that sample's own cells only) or globally (pooled across
    every sample's filtered cells), then combine as sum_c(weight_c * centroid_c).

    weight_c = freq_c (that sample's own concept frequency), or
        freq_c * sprite_weights[c] if sprite_weights is given.
    Weights are normalized by sum(|weight|) rather than sum(weight) -- sprite
    weights (log2fc-based) can be negative, so plain sum() risks a near-zero or
    negative denominator; sum(|weight|) keeps the combination well-scaled while
    preserving each concept's sign (a concept the prospector learned as enriched
    in the *other* class pulls the summary vector the other way, rather than
    being flattened to a magnitude-only re-weighting). Without sprite_weights,
    weights are already all non-negative frequencies summing to 1, so this is a
    no-op.

    cell_filter: "all" (every cell) or "salient_hybrid" (salient cells if the
        sample has any, else all -- see salient_hybrid_keep_mask).

    cell_weights: optional non-negative per-cell weights (use with cell_filter="all"). Cells
        then count by weight, both in freq_c and in the centroids (weighted means). All-ones
        weights reproduce cell_filter="all"; 0/1 weights reproduce "salient_hybrid" for samples
        with any weight-1 cell.

    Returns (sample_ids, X), X shape (n_samples, values.shape[1]).
    """
    sample_id = np.asarray(obs["sample_id"])
    is_salient = np.asarray(obs["is_salient"])
    concept = np.asarray(obs["concept"])

    if cell_filter == "salient_hybrid":
        keep = salient_hybrid_keep_mask(sample_id, is_salient)
    elif cell_filter == "all":
        keep = np.ones(len(sample_id), dtype=bool)
    else:
        raise ValueError(f"cell_filter must be 'all' or 'salient_hybrid', got {cell_filter!r}")
    values, sample_id, concept = values[keep], sample_id[keep], concept[keep]
    w = np.ones(len(sample_id)) if cell_weights is None else np.asarray(cell_weights, dtype=float)[keep]

    if centroid_scope not in ("per_patient", "global"):
        raise ValueError(f"centroid_scope must be 'per_patient' or 'global', got {centroid_scope!r}")

    global_centroids = None
    if centroid_scope == "global":
        global_centroids = {
            c: np.average(values[concept == c], axis=0, weights=w[concept == c])
            for c in range(n_concepts) if w[concept == c].sum() > 0
        }

    unique_samples = sorted(set(sample_id.tolist()))
    X = []
    for s in unique_samples:
        sample_rows = sample_id == s
        sample_values, sample_concept, sample_w = values[sample_rows], concept[sample_rows], w[sample_rows]

        weights, centroids = [], []
        for c in range(n_concepts):
            c_rows = sample_concept == c
            if not sample_w[c_rows].sum() > 0:
                continue
            freq_c = sample_w[c_rows].sum() / sample_w.sum()
            weight_c = freq_c * sprite_weights[c] if sprite_weights is not None else freq_c
            centroid_c = (
                global_centroids[c] if centroid_scope == "global"
                else np.average(sample_values[c_rows], axis=0, weights=sample_w[c_rows])
            )
            weights.append(weight_c)
            centroids.append(centroid_c)

        weights = np.array(weights)
        denom = np.abs(weights).sum()
        if denom > 0:
            weights = weights / denom
        X.append(np.sum(np.stack(centroids) * weights[:, None], axis=0))

    return unique_samples, np.stack(X)
