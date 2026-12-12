"""
Figure 4: per-group feature importances from the Step9 knowledge-distillation ensemble
(one-vs-rest elasticnet, outputs/elasticnet_model_2-13.obj -- Step9 cell 68).

Heatmap rows = the 12 salient cell groups (one OvR estimator each; the non-salient (-1)
estimator is left out), columns = the 34 features (29 markers + 5 morphology, Step9's
`all_feats` order), entries = beta coefficients on MinMax-scaled features, BWR centered
at 0. A value is bold when that (group, feature) pair is significant in the Step5 volcano
plots (Step5-CellExpression.ipynb cells 53-57): salient cells of group g vs all non-salient
cells, Welch t-test, BH-FDR across features, p_adj < 0.05 and |log2FC| >= log2(1.5).

Note the two contrasts differ: beta is group-vs-rest (incl. other salient groups) from a
multivariate model, the volcano test is group-vs-non-salient per feature -- so a bold
entry can carry the opposite sign of its log2FC (counted and printed).

The volcano stats need one pass over dfGs_all.csv (11.7GB): streamed in chunks into
per-group n/sum/sum-of-squares (Welch's t is exact from these), cached to --stats-cache.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
DFGS_ALL = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/top_model_results_final/dfGs_all.csv"
)
FEATS_GRAPH = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/for_ml/for_prospect_final/S3.obj"
)
MORPH_FEATS = ["AREA_CELL", "ECCENTRICITY", "MAJORAXISLENGTH", "MINORAXISLENGTH", "PERIMETER"]
ALPHA, FC_THRESH = 0.05, np.log2(1.5)  # same thresholds as the Step5 volcano plots


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.path.join(OUT, "elasticnet_model_2-13.obj"))
    p.add_argument("--dfgs-all", default=DFGS_ALL)
    p.add_argument("--stats-cache", default=os.path.join(OUT, "volcano_stats_by_group.csv"))
    p.add_argument("--output", default=os.path.join(OUT, "fig4_group_coef_heatmap.png"))
    p.add_argument("--chunksize", type=int, default=200_000)
    return p.parse_args()


def feature_names():
    from utils import deserialize

    G = deserialize(FEATS_GRAPH)
    return list(G.nodes[0]["biomarker_expression"].keys()) + MORPH_FEATS  # == Step9's all_feats


def volcano_stats(path, feats, chunksize):
    """Streams dfGs_all.csv -> long DataFrame (group, feature, log2fc, p, p_adj, sig), matching
    Step5's diffexp_stats (eps=1e-12, Welch t, BH-FDR within each group)."""
    from scipy.stats import ttest_ind_from_stats
    from statsmodels.stats.multitest import multipletests

    d = len(feats)
    acc = {}  # group (-1 = non-salient) -> [n, sum, sumsq]
    for chunk in pd.read_csv(path, usecols=["salient", "raw"], chunksize=chunksize):
        X = np.array([np.array(s.strip("[]").split(), dtype=float) for s in chunk["raw"]])
        assert X.shape[1] == d, f"parsed raw width {X.shape[1]} != {d} features"
        g = pd.to_numeric(chunk["salient"], errors="coerce").fillna(-1).astype(int).to_numpy()
        for grp in np.unique(g):
            Xg = X[g == grp]
            a = acc.setdefault(grp, [0, np.zeros(d), np.zeros(d)])
            a[0] += len(Xg); a[1] += Xg.sum(0); a[2] += (Xg ** 2).sum(0)
        print(f"  ... {sum(a[0] for a in acc.values()):,} cells", flush=True)

    def mean_std(grp):
        n, s, ss = acc[grp]
        mean = s / n
        return mean, np.sqrt(np.maximum(ss - n * mean ** 2, 0) / (n - 1)), n  # ddof=1, as ttest_ind

    m0, s0, n0 = mean_std(-1)
    rows = []
    for grp in sorted(k for k in acc if 0 <= k <= 11):
        m1, s1, n1 = mean_std(grp)
        if n1 < 2:
            continue
        log2fc = np.log2((m1 + 1e-12) / (m0 + 1e-12))
        _, p = ttest_ind_from_stats(m1, s1, n1, m0, s0, n0, equal_var=False)
        _, p_adj, _, _ = multipletests(p, alpha=ALPHA, method="fdr_bh")
        sig = (p_adj < ALPHA) & (np.abs(log2fc) >= FC_THRESH)
        rows += [dict(group=grp, feature=f, n_case=n1, n_ctrl=n0, log2fc=log2fc[j], p=p[j],
                      p_adj=p_adj[j], sig=sig[j]) for j, f in enumerate(feats)]
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    from utils import deserialize

    feats = feature_names()
    clf = deserialize(args.model)
    classes = list(clf.classes_)
    groups = list(range(12))
    beta = np.stack([clf.estimators_[classes.index(g)].coef_[0] for g in groups])  # (12, 34)
    assert beta.shape == (12, len(feats))

    if os.path.exists(args.stats_cache):
        stats = pd.read_csv(args.stats_cache)
    else:
        print(f"streaming {args.dfgs_all} for volcano stats")
        stats = volcano_stats(args.dfgs_all, feats, args.chunksize)
        stats.to_csv(args.stats_cache, index=False)
    sig = stats.pivot(index="group", columns="feature", values="sig").reindex(index=groups, columns=feats)
    log2fc = stats.pivot(index="group", columns="feature", values="log2fc").reindex(index=groups, columns=feats)
    sig = sig.fillna(False).astype(bool).to_numpy()

    disagree = sig & (np.sign(beta) != np.sign(log2fc.to_numpy())) & (beta != 0)
    print(f"bold (significant) entries: {sig.sum()} / {sig.size}; "
          f"of those, beta sign opposite log2FC: {disagree.sum()}")
    pd.DataFrame(beta, index=[f"Group {g}" for g in groups], columns=feats).to_csv(
        args.output.rsplit(".", 1)[0] + "_betas.csv")  # table view of the heatmap
    plot_heatmap(beta, sig, feats, groups, args.output)
    print(f"saved {args.output}")


def plot_heatmap(beta, sig, feats, groups, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmax = np.abs(beta).max()
    fig, ax = plt.subplots(figsize=(20, 12))  # same canvas as Fig 6 (Step11 clustermap)
    im = ax.imshow(beta, cmap="bwr", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(feats)), feats, rotation=90, fontsize=11)
    ax.set_yticks(np.arange(len(groups)), [f"Group {g}" for g in groups], fontsize=12)
    ax.set_xticks(np.arange(len(feats) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(groups) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(beta.shape[0]):
        for j in range(beta.shape[1]):
            v = beta[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if sig[i, j] else "normal",
                    color="white" if abs(v) > 0.6 * vmax else "#0b0b0b")
            if sig[i, j]:  # outline significant cells too: bold alone is easy to miss
                ax.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False,
                                           edgecolor="#0b0b0b", linewidth=2, zorder=3))
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("β coefficient (one-vs-rest ElasticNet, MinMax-scaled features)", fontsize=12)
    ax.set_title("Feature importance by salient cell group  ·  bold + outlined = significant in volcano plot "
                 "(group vs non-salient, BH-FDR < 0.05, |log2FC| ≥ log2 1.5)", fontsize=13, loc="left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, facecolor="white")
    if output_path.endswith(".png"):  # vector copy for the paper
        fig.savefig(output_path[:-4] + ".pdf", facecolor="white")


if __name__ == "__main__":
    main()
