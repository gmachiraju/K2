"""
Evidence for what the prospector learned, all on the same 5 folds as the verifier suite
(StratifiedKFold(5, shuffle, random_state=42) over samples sorted by id):

1. Permutation tests (labels shuffled, everything refit per permutation):
     composition  -- elasticnet on each sample's concept + concept-pair shares (sprite vector)
     score-frac   -- fraction of a held-out sample's cells with prospect score > 0 under the
                     training-fold kernel (no downstream model)
     score-mean   -- that sample's mean prospect score
2. Kernel stability and attribution faithfulness:
     per term: folds selected (of 5), mean fold weight, sign consistency, full-kernel weight
     keep/delete the training fold's top-k |weight| terms vs random k terms (composition model)
3. Concept biology:
     per-concept marker profile (cohort z-scores of the 29 markers + 5 morphology features,
     epithelial fraction) and, by class, each concept's radius-r neighborhood composition.

Caveat: concepts come from the label-informed encoder, so all of this is conditional on them.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import prospect_population as pp
import run_verifier_suite as rvs

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
# Order of each node's 34-d 'raw' vector, recovered by matching values against the named
# biomarker_expression / morphology attributes (unambiguous for all 34).
RAW_FEATURES = [
    "AKT", "AMPHIREGULIN", "BETA_CATENIN", "BETA_TUBULIN", "CA9", "CK5", "CK7", "CMET", "CYCLIN_B",
    "ECAD", "EGFR", "EGFR_PY1068", "ERK", "ERK1_2_PT202_PY204", "HER2", "IGF1R", "NAKATPASE", "P21",
    "P4EBP1", "PANKERATIN", "PGSK3BETA", "PHISTONEH3", "PHOSPHOTYROSINE", "PTEN", "RRM1", "S6",
    "STAT3", "STAT3_PY705", "VGFR2", "AREA_CELL", "ECCENTRICITY", "MAJORAXISLENGTH",
    "MINORAXISLENGTH", "PERIMETER",
]

_CTX = {}  # per-worker state for the permutation pool


def composition_features(sprites, sids):
    X = np.stack([sprites[s] for s in sids]).astype(float)
    k = pp.N_CONCEPTS
    return X, np.hstack([X[:, :k] / X[:, :k].sum(1, keepdims=True), X[:, k:] / X[:, k:].sum(1, keepdims=True)])


def _stats(y):
    """[composition AUROC, score-frac AUROC, score-mean AUROC], fold means, for labels y."""
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score

    c = _CTX
    out = []
    for tr, te in c["folds"]:
        p = clone(c["clf"]).fit(c["F"][tr], y[tr]).predict_proba(c["F"][te])[:, 1]
        B = pp.fit_inferential_kernel(c["X"][tr], y[tr], c["alpha"], c["tau"])
        s = pp.cell_scores(c["counts"], B)
        frac = np.bincount(c["cell_sample"], s > 0) / c["n_cells"]
        mean = np.bincount(c["cell_sample"], s) / c["n_cells"]
        out.append([roc_auc_score(y[te], p), roc_auc_score(y[te], frac[te]), roc_auc_score(y[te], mean[te])])
    return np.mean(out, axis=0)


def _perm(seed):
    y = np.random.default_rng(seed).permutation(_CTX["y"])
    return _stats(y)


def _init(ctx):
    _CTX.update(ctx)


def permutation_tests(ctx, n_perm, n_procs):
    from multiprocessing import Pool

    _init(ctx)
    observed = _stats(ctx["y"])
    with Pool(n_procs, initializer=_init, initargs=(ctx,)) as pool:
        null = np.array(pool.map(_perm, range(n_perm), chunksize=4))
    names = ["composition", "score-frac", "score-mean"]
    return pd.DataFrame({
        "statistic": names, "observed_auroc": observed,
        "null_mean": null.mean(0), "null_p95": np.percentile(null, 95, axis=0),
        "p_value": [(1 + (null[:, i] >= observed[i]).sum()) / (1 + n_perm) for i in range(3)],
        "n_perm": n_perm,
    }), pd.DataFrame(null, columns=names)


def stability_and_faithfulness(ctx, B_full, n_random):
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score

    keys = [str(k) for k in pp.hash_keys()]
    kernels = np.stack([pp.fit_inferential_kernel(ctx["X"][tr], ctx["y"][tr], ctx["alpha"], ctx["tau"])
                        for tr, _ in ctx["folds"]])
    sel = (kernels != 0).sum(0)
    signs = np.sign(kernels)
    stability = pd.DataFrame({
        "term": keys, "folds_selected": sel, "mean_fold_weight": kernels.mean(0),
        "sign_consistent": [len(set(signs[:, i][signs[:, i] != 0])) <= 1 for i in range(len(keys))],
        "full_kernel_weight": B_full,
    }).sort_values("folds_selected", ascending=False, kind="stable")

    F, y, folds, clf = ctx["F"], ctx["y"], ctx["folds"], ctx["clf"]
    p_all = np.arange(F.shape[1])

    def cv(cols):  # cols: fold index -> feature columns
        return np.mean([roc_auc_score(y[te], clone(clf).fit(F[tr][:, cols(f)], y[tr])
                                      .predict_proba(F[te][:, cols(f)])[:, 1]) for f, (tr, te) in enumerate(folds)])

    rng = np.random.default_rng(0)
    rows = []
    for k in [5, 10, int(np.round((kernels != 0).sum(1).mean()))]:
        top = lambda f: np.argsort(-np.abs(kernels[f]))[:k]
        rand = [rng.choice(p_all, k, replace=False) for _ in range(n_random)]
        keep_r = [cv(lambda f, r=r: r) for r in rand]
        del_r = [cv(lambda f, r=r: np.setdiff1d(p_all, r)) for r in rand]
        rows.append({"k": k, "keep_top": cv(top), "keep_random_mean": np.mean(keep_r),
                     "keep_random_p95": np.percentile(keep_r, 95),
                     "delete_top": cv(lambda f: np.setdiff1d(p_all, top(f))),
                     "delete_random_mean": np.mean(del_r), "delete_random_p5": np.percentile(del_r, 5)})
        print(f"  faithfulness k={k}: {rows[-1]}", flush=True)
    return stability, pd.DataFrame(rows), kernels


def concept_biology(counts, label_dict, graphs_dir):
    import verifier_features as vf

    raw, obs = vf.load_node_attr(graphs_dir, "raw")
    cell_type, obs2 = vf.load_node_attr(graphs_dir, "cell_type")
    assert obs[["sample_id", "node"]].equals(obs2[["sample_id", "node"]])
    assert raw.shape[1] == len(RAW_FEATURES)
    concept = counts.set_index(["sample_id", "node"])["concept"].loc[
        pd.MultiIndex.from_frame(obs[["sample_id", "node"]])].to_numpy()
    z = (raw - raw.mean(0)) / raw.std(0)
    markers = pd.DataFrame(z, columns=RAW_FEATURES).groupby(concept).mean()
    markers["epithelial_frac"] = pd.Series(cell_type.ravel() == 1.0).groupby(concept).mean()
    markers["n_cells"] = pd.Series(concept).value_counts().sort_index()

    # Neighborhood composition by class: mean share of each concept among a cell's radius-r
    # neighbors (itself excluded), per (class, concept), averaged per sample first.
    nb = counts[pp.COUNT_COLS].to_numpy().astype(float)
    nb[np.arange(len(nb)), counts["concept"].to_numpy()] -= 1  # drop the cell itself
    share = nb / np.maximum(nb.sum(1, keepdims=True), 1)
    df = pd.DataFrame(share, columns=range(pp.N_CONCEPTS)).assign(
        sample_id=counts["sample_id"].to_numpy(), concept=counts["concept"].to_numpy())
    per_sample = df.groupby(["sample_id", "concept"]).mean()
    per_sample["y"] = per_sample.index.get_level_values("sample_id").map(label_dict)
    neighborhoods = per_sample.groupby(["y", "concept"]).mean()
    return markers, neighborhoods


def plot_markers(markers, sprite_weights, path):
    """Concept x marker heatmap (cohort z-scores); diverging blue-gray-orange, rows by kernel weight."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    order = sorted(markers.index, key=lambda c: -sprite_weights[c])
    M = markers.loc[order, RAW_FEATURES]
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e1e0d9", "#eb6834"])
    lim = np.nanpercentile(np.abs(M.to_numpy()), 98)
    fig, ax = plt.subplots(figsize=(13, 0.4 * len(order) + 2.4))
    im = ax.imshow(M.to_numpy(), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(RAW_FEATURES)))
    ax.set_xticklabels(RAW_FEATURES, rotation=90, fontsize=8, color=rvs.INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"concept {c} ({sprite_weights[c]:+.1f}; epi {markers.loc[c, 'epithelial_frac']:.0%})"
                        for c in order], fontsize=8, color=rvs.INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("mean cohort z-score", color=rvs.INK)
    ax.set_title("Prospector concepts: marker profiles (rows ordered by kernel weight; class 1 at top)",
                 color=rvs.INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs-dir", default=rvs.DEFAULT_GRAPHS_DIR)
    p.add_argument("--label-dict", default=rvs.DEFAULT_LABEL_DICT)
    p.add_argument("--k2model-path", default=rvs.DEFAULT_K2MODEL_PATH)
    p.add_argument("--counts-cache", default=os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl"))
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-random", type=int, default=100, help="random term sets per k (faithfulness)")
    p.add_argument("--n-procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--prefix", default=os.path.join(OUT_DIR, "prospector_evidence"))
    p.add_argument("--skip", nargs="*", default=[], choices=["perm", "faith", "bio"])
    args = p.parse_args()

    from sklearn.model_selection import StratifiedKFold

    from train_verifiers import build_verifier_zoo
    from utils import deserialize, deserialize_model

    label_dict = deserialize(args.label_dict)
    model = deserialize_model(args.k2model_path)
    counts = pd.read_pickle(args.counts_cache)
    sprites = pp.sprite_vectors(counts)
    sids = sorted(sprites)
    X, F = composition_features(sprites, sids)
    y = np.array([label_dict[s] for s in sids])
    assert np.allclose(pp.fit_inferential_kernel(X, y, model.hparams["alpha"], model.hparams["tau"]), model.B)
    cell_sample = pd.Index(sids).get_indexer(counts["sample_id"])
    ctx = {"X": X, "F": F, "y": y, "counts": counts, "cell_sample": cell_sample,
           "n_cells": np.bincount(cell_sample), "alpha": model.hparams["alpha"], "tau": model.hparams["tau"],
           "clf": build_verifier_zoo()["elasticnet"],
           "folds": list(StratifiedKFold(5, shuffle=True, random_state=42).split(F, y))}

    if "perm" not in args.skip:
        summary, null = permutation_tests(ctx, args.n_perm, args.n_procs)
        print(summary.to_string(index=False, float_format="%.4f"), flush=True)
        summary.to_csv(f"{args.prefix}_permutation.csv", index=False)
        null.to_csv(f"{args.prefix}_permutation_null.csv", index=False)
    if "faith" not in args.skip:
        stability, faith, _ = stability_and_faithfulness(ctx, model.B, args.n_random)
        print(stability.head(31).to_string(index=False, float_format="%.3f"), flush=True)
        stability.to_csv(f"{args.prefix}_kernel_stability.csv", index=False)
        faith.to_csv(f"{args.prefix}_faithfulness.csv", index=False)
    if "bio" not in args.skip:
        markers, neighborhoods = concept_biology(counts, label_dict, args.graphs_dir)
        markers.to_csv(f"{args.prefix}_concept_markers.csv")
        neighborhoods.to_csv(f"{args.prefix}_concept_neighborhoods.csv")
        plot_markers(markers, pp.sprite_weights(model.B), f"{args.prefix}_concept_markers.png")
        print(markers.round(2).to_string(), flush=True)
    print(f"saved {args.prefix}_*")


if __name__ == "__main__":
    main()
