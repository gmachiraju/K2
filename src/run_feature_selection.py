"""
Does choosing markers with the prospector's salient cells help patient classification?

Inside each fold (same 5 folds as the verifier suite), using training samples only, the
34 raw features are ranked by:
  prospector -- |standardized mean difference| between cells with positive fold-kernel score
                and all other cells (both classes pooled; the kernel is refit on the fold)
  class      -- plain supervised baseline: Mann-Whitney p of training samples' per-marker means,
                class 1 vs class 0
and the top k are kept. Fixed lists: Step10's TF1/TF2 (picked by Step9's labelers, which saw
salient cells of every sample, so they're not fold-clean). Random: --n-random sets per k.
Each subset is scored on per-sample means over all cells, and over positive-score cells in
both classes (samples with none fall back to all cells), with the same elasticnet. Arms: "mean"
(per-sample means), "kw-cohort" (fold-kernel-weighted cohort concept centroids) and "kw-patient"
(the same over each sample's own concept centroids), as in run_symmetric_saliency.py. Both are computed per column, so a subset is just a column slice.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import prospect_population as pp
import run_verifier_suite as rvs
from prospector_evidence import RAW_FEATURES

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
TF1 = ["ERK", "EGFR", "MAJORAXISLENGTH", "STAT3_PY705", "CA9"]
TF2 = TF1 + ["PERIMETER", "PANKERATIN", "CMET", "NAKATPASE", "ECAD", "MINORAXISLENGTH", "S6", "PTEN",
             "STAT3", "EGFR_PY1068", "P4EBP1", "CK7", "HER2", "CYCLIN_B", "PHISTONEH3"]


def sample_means(values, cell_sample, n_samples, keep=None):
    """Per-sample mean of `values` over kept cells; samples with no kept cell use all cells."""
    w = np.ones(len(values)) if keep is None else keep.astype(float)
    n = np.bincount(cell_sample, w, minlength=n_samples)
    w = np.where((n == 0)[cell_sample], 1.0, w)
    sums = np.stack([np.bincount(cell_sample, w * values[:, j], minlength=n_samples) for j in range(values.shape[1])], 1)
    return sums / np.bincount(cell_sample, w, minlength=n_samples)[:, None]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label-dict", default=rvs.DEFAULT_LABEL_DICT)
    p.add_argument("--k2model-path", default=rvs.DEFAULT_K2MODEL_PATH)
    p.add_argument("--counts-cache", default=os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl"))
    p.add_argument("--n-random", type=int, default=100)
    p.add_argument("--output", default=os.path.join(OUT_DIR, "feature_selection_results.csv"))
    args = p.parse_args()

    from scipy.stats import mannwhitneyu
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    import verifier_features as vf
    from train_verifiers import build_verifier_zoo
    from utils import deserialize, deserialize_model

    label_dict = deserialize(args.label_dict)
    model = deserialize_model(args.k2model_path)
    counts = pd.read_pickle(args.counts_cache)
    raw, obs = vf.load_node_attr(rvs.DEFAULT_GRAPHS_DIR, "raw")
    counts = counts.set_index(["sample_id", "node"]).loc[pd.MultiIndex.from_frame(obs[["sample_id", "node"]])].reset_index()
    sprites = pp.sprite_vectors(counts)
    sids = sorted(sprites)
    X_sprite = np.stack([sprites[s] for s in sids])
    y = np.array([label_dict[s] for s in sids])
    cell_sample = pd.Index(sids).get_indexer(obs["sample_id"])
    assert (cell_sample >= 0).all()
    # Self-check: sample_means against a direct mean for one sample.
    assert np.allclose(sample_means(raw[:, :3], cell_sample, len(sids))[0], raw[cell_sample == 0, :3].mean(0))

    clf = build_verifier_zoo()["elasticnet"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_sprite, y))
    rng = np.random.default_rng(0)  # same random sets in every fold -> one CV score per set
    draws = {k: [rng.choice(raw.shape[1], k, replace=False) for _ in range(args.n_random)] for k in [5, 10, 20]}
    idx = {f: i for i, f in enumerate(RAW_FEATURES)}
    rows = []
    for fold, (tr, te) in enumerate(folds):
        B = pp.fit_inferential_kernel(X_sprite[tr], y[tr], model.hparams["alpha"], model.hparams["tau"])
        pos = pp.cell_scores(counts, B) > 0
        train_cells = np.isin(cell_sample, tr)
        a, b = raw[train_cells & pos], raw[train_cells & ~pos]
        smd = np.abs(a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2)
        M_all = sample_means(raw, cell_sample, len(sids))
        M_pos = sample_means(raw, cell_sample, len(sids), keep=pos)
        sw = pp.sprite_weights(B)
        kw = lambda m, f, v=raw, scope="global": vf.compute_patient_concept_features(
            v, obs.assign(concept=counts["concept"].to_numpy(), is_salient=m), cell_filter=f,
            centroid_scope=scope, sprite_weights=sw)[1]
        K_all, K_pos = kw(pos, "all"), kw(pos, "salient_hybrid")
        P_all, P_pos = kw(pos, "all", scope="per_patient"), kw(pos, "salient_hybrid", scope="per_patient")
        if fold == 0:  # self-check: column slice == recomputing on the subset
            assert np.allclose(K_pos[:, :3], kw(pos, "salient_hybrid", raw[:, :3]))
            assert np.allclose(P_pos[:, :3], kw(pos, "salient_hybrid", raw[:, :3], "per_patient"))
        cls_p = np.array([mannwhitneyu(M_all[tr][y[tr] == 1, j], M_all[tr][y[tr] == 0, j]).pvalue
                          for j in range(raw.shape[1])])
        subsets = [("all34", None, np.arange(raw.shape[1])),
                   ("TF1", None, np.array([idx[f] for f in TF1])), ("TF2", None, np.array([idx[f] for f in TF2]))]
        for k in [5, 10, 20]:
            subsets += [("prospector", k, np.argsort(-smd)[:k]), ("class", k, np.argsort(cls_p)[:k])]
            subsets += [(f"random{d}", k, cols) for d, cols in enumerate(draws[k])]
        for arm, cells, M in [("mean", "all", M_all), ("mean", "score>0", M_pos),
                              ("kw-cohort", "all", K_all), ("kw-cohort", "score>0", K_pos),
                              ("kw-patient", "all", P_all), ("kw-patient", "score>0", P_pos)]:
            for name, k, cols in subsets:
                pr = clone(clf).fit(M[tr][:, cols], y[tr]).predict_proba(M[te][:, cols])[:, 1]
                rows.append({"fold": fold, "arm": arm, "cells": cells, "selection": name, "k": k or len(cols),
                             "auroc": roc_auc_score(y[te], pr), "auprc": average_precision_score(y[te], pr),
                             "features": ";".join(RAW_FEATURES[c] for c in cols)})
        print(f"fold {fold}: prospector top-5 {[RAW_FEATURES[c] for c in np.argsort(-smd)[:5]]}, "
              f"class top-5 {[RAW_FEATURES[c] for c in np.argsort(cls_p)[:5]]}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.output, index=False)
    cv = res.groupby(["arm", "cells", "selection", "k"])[["auroc", "auprc"]].mean().reset_index()  # mean over folds
    is_rand = cv["selection"].str.startswith("random")
    rand = cv[is_rand].groupby(["arm", "cells", "k"]).auroc.agg(random_mean="mean", random_p95=lambda a: np.percentile(a, 95))
    named = cv[~is_rand].join(rand, on=["arm", "cells", "k"])
    named.to_csv(args.output.replace(".csv", "_summary.csv"), index=False)
    print(named.round(3).to_string(index=False))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
