"""
How much of each class does the prospector flag when the threshold is set on the whole
cohort instead of per sample? Also home of the kernel helpers run_symmetric_saliency.py
uses to refit the prospector per CV fold.

The stored/label-free saliency (test_signal.get_binary_P) min-max rescales and Otsu-
thresholds each graph on its own, so every sample gets "salient" cells by construction and
flagged fractions can't be compared across samples. Raw K2Model.prospect() scores share one
scale. They're linear in the kernel: for a cell of concept c whose radius-r neighborhood
(itself included) holds n_u cells of concept u,
    score = w_node[c] + sum_u w_edge[c, u] * n_u
so one pass caches each cell's concept and 12 neighbor counts, and any kernel's scores (and
each sample's sprite vector, i.e. what the kernel is fit on) follow without re-prospecting.

Thresholds compared on the pooled population:
  otsu-global -- one Otsu cutoff over all cells
  sign        -- score > 0 (kernel is log2fc-based: positive leans class 1)
  otsu-sample -- the original per-sample rule, for reference

Caveat: the saved kernel was fit on all 254 samples' labels, so class separation here is
in-sample. run_symmetric_saliency.py refits it per fold.
"""
import argparse
import glob
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import run_verifier_suite as rvs

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
N_CONCEPTS = 12  # the paper's model; helpers below infer K from their inputs (config_specificity_scan.py, any K)
COUNT_COLS = [f"n{u}" for u in range(N_CONCEPTS)]


def count_cols(k):
    return [f"n{u}" for u in range(k)]


def _k_of_counts(counts):
    return sum(c[0] == "n" and c[1:].isdigit() for c in counts.columns)


def _k_of_kernel(B):
    """len(B) = k + k(k+1)/2 (nodes, then a<=b pairs)."""
    k = int(round((-3 + np.sqrt(9 + 8 * len(B))) / 2))
    assert k + k * (k + 1) // 2 == len(B), f"kernel length {len(B)} is not k + k(k+1)/2"
    return k


# --- one pass over the graphs: concept + neighbor-concept counts per cell ----------
def _count_graph(path):
    import networkx as nx

    import c2s_process as c2sp
    from utils import deserialize

    G = deserialize(path)
    S = rvs._MODEL.construct_sprite(G)
    nodes = list(S.nodes)
    concept = np.array([S.nodes[n]["emb"] for n in nodes])
    index = dict(zip(nodes, range(len(nodes))))
    k = rvs._MODEL.k
    counts = np.zeros((len(nodes), k), dtype=np.int32)
    for i, n in enumerate(nodes):  # same neighborhood as K2Model.prospect's ego_graph(radius=r)
        hood = [index[u] for u in nx.single_source_shortest_path_length(S, n, cutoff=rvs._MODEL.r)]
        counts[i] = np.bincount(concept[hood], minlength=k)
    df = pd.DataFrame(counts, columns=count_cols(k))
    df.insert(0, "sample_id", c2sp._sample_id_from_path(path))
    df.insert(1, "node", nodes)
    df.insert(2, "concept", concept)
    df.insert(3, "graph_concept", [G.nodes[n].get("concept") for n in nodes])
    return df


def load_counts(graphs_dir, k2model_path, n_procs, cache_path):
    from multiprocessing import Pool

    if os.path.exists(cache_path):
        return pd.read_pickle(cache_path)
    paths = sorted(glob.glob(os.path.join(graphs_dir, "*.obj")))
    print(f"counting neighborhoods in {len(paths)} graphs on {n_procs} procs")
    with Pool(n_procs, initializer=rvs._init_worker, initargs=(k2model_path,)) as pool:
        counts = pd.concat(pool.imap_unordered(_count_graph, paths, chunksize=2), ignore_index=True)
    counts = counts.sort_values(["sample_id", "node"], ignore_index=True)
    counts.to_pickle(cache_path)
    return counts


# --- kernel helpers ---------------------------------------------------------------
def hash_keys(k=N_CONCEPTS):
    """K2Model.hash_keys for the complete-with-self-loops motif graph: nodes, then (a<=b) pairs."""
    return list(range(k)) + [(a, b) for a in range(k) for b in range(a, k)]


def sprite_vectors(counts):
    """{sample_id: K2Model.embed_sprite vector} from cached counts (motif_graph_weight's sums)."""
    k = _k_of_counts(counts)
    keys, cols = hash_keys(k), count_cols(k)
    out = {}
    for sid, df in counts.groupby("sample_id", sort=True):
        c = df["concept"].to_numpy()
        E = np.zeros((k, k))
        np.add.at(E, c, df[cols].to_numpy())  # E[c, u]: sum of n_u over concept-c cells
        mono = np.bincount(c, minlength=k)
        out[sid] = np.array([mono[key] if isinstance(key, int) else
                             (E[key] if key[0] == key[1] else E[key] + E[key[::-1]]) for key in keys])
    return out


def fit_inferential_kernel(X, y, alpha, tau):
    """K2Model.tfidf + train_inferential_k2, on raw sprite vectors X (n_samples, 90)."""
    import scipy.stats

    from k2 import EPS

    n = X.shape[0]
    idf = np.log(n / (1 + np.count_nonzero(X, axis=0)))
    X = X / X.sum(axis=1, keepdims=True) * idf
    y = np.asarray(y).astype(int)
    log2fc = np.log2((X[y == 1].mean(axis=0) + EPS) / (X[y == 0].mean(axis=0) + EPS))
    p = X.shape[1]
    pvals = np.array([scipy.stats.mannwhitneyu(X[y == 1, i], X[y == 0, i])[1] * p for i in range(p)])
    return log2fc * ~((pvals > alpha) | (np.abs(log2fc) < tau))


def kernel_arrays(B):
    """B (hash_keys order) -> node weights (k,), symmetric edge matrix (k, k)."""
    k = _k_of_kernel(B)
    w_node, W = np.zeros(k), np.zeros((k, k))
    for key, b in zip(hash_keys(k), B):
        if isinstance(key, int):
            w_node[key] = b
        else:
            W[key] = W[key[::-1]] = b
    return w_node, W


def cell_scores(counts, B):
    """K2Model.prospect scores for every cached cell under kernel B."""
    w_node, W = kernel_arrays(B)
    c = counts["concept"].to_numpy()
    return w_node[c] + (W[c] * counts[count_cols(len(w_node))].to_numpy()).sum(axis=1)


def sprite_weights(B):
    """verifier_features.load_sprite_weights from B: node weight + every incident edge, self-loop once."""
    w_node, W = kernel_arrays(B)
    return dict(enumerate(w_node + W.sum(axis=1)))


def per_sample_otsu(scores, sample_id):
    """Original rule (utils.binarize_graph_otsu): min-max per sample, then Otsu per sample."""
    from skimage.filters import threshold_otsu

    def flag(s):
        lo, hi = s.min(), s.max()
        r = (s - lo) / (hi - lo) if hi > lo else s * 0
        return r > threshold_otsu(r.to_numpy()) if hi > lo else r.astype(bool)
    return pd.Series(scores).groupby(np.asarray(sample_id)).transform(flag).to_numpy()


def check_against_saved_model(counts, model, label_dict, masks):
    """Self-checks: cached counts + helpers reproduce the saved model's sprites, kernel, scores."""
    import verifier_features as vf

    agree = (counts["concept"] == counts["graph_concept"]).mean()
    print(f"sprite concept vs graph 'concept' attr agreement: {agree:.4f}")
    sprites = sprite_vectors(counts)
    sids = sorted(sprites)
    X = np.stack([sprites[s] for s in sids])
    y = np.array([label_dict[s] for s in sids])
    B = fit_inferential_kernel(X, y, model.hparams["alpha"], model.hparams["tau"])
    assert np.allclose(B, model.B), "refit on all samples doesn't reproduce the saved kernel"
    sw = vf.load_sprite_weights(rvs.DEFAULT_K2MODEL_PATH)
    assert np.allclose([sprite_weights(B)[c] for c in range(N_CONCEPTS)], [sw[c] for c in range(N_CONCEPTS)])
    flags = per_sample_otsu(cell_scores(counts, model.B), counts["sample_id"])
    cached = np.array([masks[s][n] for s, n in zip(counts["sample_id"], counts["node"])])
    agree = (flags == cached).mean()
    print(f"per-sample Otsu on derived scores vs cached label-free masks: {agree:.4f}")
    assert agree > 0.99, "derived scores don't reproduce the label-free masks"
    print("refit on all 254 samples reproduces the saved kernel and sprite weights")
    return sids, X, y


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs-dir", default=rvs.DEFAULT_GRAPHS_DIR)
    p.add_argument("--k2model-path", default=rvs.DEFAULT_K2MODEL_PATH)
    p.add_argument("--label-dict", default=rvs.DEFAULT_LABEL_DICT)
    p.add_argument("--n-procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--counts-cache", default=os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl"))
    p.add_argument("--masks-cache", default=os.path.join(OUT_DIR, "labelfree_salient_masks.obj"))
    p.add_argument("--prefix", default=os.path.join(OUT_DIR, "prospect_population"))
    args = p.parse_args()

    from scipy.stats import mannwhitneyu
    from skimage.filters import threshold_otsu
    from sklearn.metrics import roc_auc_score
    from statsmodels.stats.multitest import multipletests
    from utils import deserialize, deserialize_model

    label_dict = deserialize(args.label_dict)
    counts = load_counts(args.graphs_dir, args.k2model_path, args.n_procs, args.counts_cache)
    model = deserialize_model(args.k2model_path)
    check_against_saved_model(counts, model, label_dict, deserialize(args.masks_cache))

    scores = counts[["sample_id", "node", "concept"]].assign(score=cell_scores(counts, model.B))
    t_global = threshold_otsu(scores["score"].to_numpy())
    print(f"pooled score: median {scores['score'].median():.2f}, global Otsu cutoff {t_global:.2f}")
    scores["otsu-global"] = scores["score"] > t_global
    scores["sign"] = scores["score"] > 0
    scores["otsu-sample"] = per_sample_otsu(scores["score"], scores["sample_id"])
    rules = ["otsu-global", "sign", "otsu-sample"]

    # --- per-sample flagged fraction by class (unit = sample) ---------------------
    frac = scores.groupby("sample_id")[rules + ["score"]].mean()
    y = frac.index.map(label_dict).to_numpy().astype(int)
    summary = pd.DataFrame([{
        "rule": col if col != "score" else "mean raw score",
        "class0_mean": frac[col][y == 0].mean(), "class1_mean": frac[col][y == 1].mean(),
        "class0_median": frac[col][y == 0].median(), "class1_median": frac[col][y == 1].median(),
        "mwu_p": mannwhitneyu(frac[col][y == 1], frac[col][y == 0]).pvalue,
        "auroc_as_score": roc_auc_score(y, frac[col]),
    } for col in rules + ["score"]])
    print(f"\nper-sample flagged fraction (n0={(y == 0).sum()}, n1={(y == 1).sum()})")
    print(summary.to_string(index=False, float_format="%.3f"))

    # --- per concept (unit = sample) -------------------------------------------------
    # within = fraction of a sample's concept-c cells flagged; share = concept c's share of the
    # sample's flagged cells; cells = concept c's share of all the sample's cells.
    sw = sprite_weights(model.B)
    cell_share = pd.crosstab(scores["sample_id"], scores["concept"], normalize="index").reindex(frac.index)
    rows = []
    for rule in ["otsu-global", "sign"]:
        within = scores.groupby(["sample_id", "concept"])[rule].mean().unstack().reindex(frac.index)
        flagged = scores[scores[rule]]
        share = pd.crosstab(flagged["sample_id"], flagged["concept"], normalize="index") \
            .reindex(index=frac.index, columns=cell_share.columns).fillna(0)  # nothing flagged -> 0
        for c in cell_share.columns:
            w, ok = within[c], within[c].notna()
            rows.append({
                "rule": rule, "concept": c, "sprite_weight": sw[c],
                "mean_score": scores.loc[scores["concept"] == c, "score"].mean(),
                "cells_c0": cell_share[c][y == 0].mean(), "cells_c1": cell_share[c][y == 1].mean(),
                "cells_p": mannwhitneyu(cell_share[c][y == 1], cell_share[c][y == 0]).pvalue,
                "within_c0": w[(y == 0) & ok].mean(), "within_c1": w[(y == 1) & ok].mean(),
                "within_p": mannwhitneyu(w[(y == 1) & ok], w[(y == 0) & ok]).pvalue,
                "share_c0": share[c][y == 0].mean(), "share_c1": share[c][y == 1].mean(),
                "share_p": mannwhitneyu(share[c][y == 1], share[c][y == 0]).pvalue,
            })
    concepts = pd.DataFrame(rows)
    for col in ["cells_p", "within_p", "share_p"]:  # BH over the 12 concepts, per rule
        concepts[col[:-1] + "q"] = concepts.groupby("rule")[col].transform(
            lambda p: multipletests(p, method="fdr_bh")[1])
    concepts = concepts.drop(columns=["cells_p", "within_p", "share_p"])
    for rule in ["otsu-global", "sign"]:
        print(f"\nper concept, rule={rule} (q = BH over 12 concepts)")
        print(concepts[concepts["rule"] == rule].drop(columns="rule").to_string(index=False, float_format="%.3f"))

    frac.assign(y=y).to_csv(f"{args.prefix}_per_sample.csv")
    summary.to_csv(f"{args.prefix}_summary.csv", index=False)
    concepts.to_csv(f"{args.prefix}_concepts.csv", index=False)
    print(f"\nsaved {args.prefix}_{{per_sample,summary,concepts}}.csv")


if __name__ == "__main__":
    main()
