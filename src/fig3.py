"""
Figure 3: cell groups vs expression-based clusters. Ports Step5 (A-C) and Step7 (D) into one layout
(docs/.../figure-layouts/fig3.png).
  A  3D PCA of population mean vectors (mean_dict.obj: 12 k-means clusters + 12 groups, 34 features)
  B  average-linkage cosine dendrogram of the same means; geometric CV of pairwise cosine distances
     (res_dict_cd.obj) between clusters, between groups, and between clusters & groups, 95% bootstrap CI
  C  cells per cluster / per group (log scale) and cluster x group Jaccard overlap (fig_common.cell_table)
  D  mean Moran's I per population across samples (moran_dict*_final.obj), +/- s.d.; dashed = mean
Writes figures/fig3_groups_vs_clusters.{pdf,png}.

Usage: python src/fig3.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import fig_common as fc
from utils import deserialize

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})


def population_means():
    d = deserialize(os.path.join(fc.HAZY_DATA, "top_model_results_final", "mean_dict.obj"))
    keys = sorted(d, key=lambda k: (k[0], k[1]))  # ('cluster', i) then ('concept', i)
    X = np.vstack([np.asarray(d[k], float) for k in keys])
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    r, c = np.where(np.isnan(X))
    X[r, c] = med[c]
    return keys, StandardScaler().fit_transform(X)


def panel_pca(ax, keys, X):
    pca = PCA(n_components=3, random_state=0)
    Z = pca.fit_transform(X)
    ev = pca.explained_variance_ratio_
    clu = np.array([k[0] == "cluster" for k in keys])
    idx = [k[1] for k in keys]
    ax.scatter(*Z[clu].T, marker="d", s=120, alpha=0.72, c=fc.CLUSTER_COLOR, edgecolor="k", linewidth=0.35, label="Clusters")
    ax.scatter(*Z[~clu].T, marker="o", s=120, alpha=0.65, c=[fc.GROUP_COLORS[i] for i, c_ in zip(idx, clu) if not c_],
               edgecolor="k", linewidth=0.3, label="Groups")
    dx = 0.025 * np.ptp(Z[:, 0])
    for (x, y, z), i in zip(Z, idx):
        ax.text(x + dx, y, z, str(i), fontsize=7, zorder=10)
    ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% var)", fontsize=9)
    ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}% var)", fontsize=9)
    ax.set_zlabel(f"PC3 ({ev[2] * 100:.1f}% var)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=22, azim=35)
    ax.set_box_aspect((1, 1, 0.9))
    ax.set_title("3D PCA of population means")
    ax.legend(loc="upper right", fontsize=8, title="Population type", title_fontsize=8)


def panel_dendrogram(ax, keys, X):
    labels = [("Cluster " if k[0] == "cluster" else "Group ") + str(k[1]) for k in keys]
    Z = linkage(X, method="average", metric="cosine")
    h = Z[:, 2]
    gray = lambda k: "0.3" if k < len(labels) else f"{0.3 + 0.6 * (Z[k - len(labels), 2] - h.min()) / (np.ptp(h) + 1e-12):.2f}"
    dendrogram(Z, labels=labels, leaf_rotation=90, leaf_font_size=8, ax=ax, link_color_func=gray)
    ax.set_ylabel("Cosine distance (average linkage)")
    ax.set_title("Hierarchical clustering of means")


def cv_geometric(x):
    x = np.asarray(x, float)
    x = x[x > 0]
    return np.nan if len(x) < 2 else np.sqrt(np.exp(np.var(np.log(x), ddof=1)) - 1.0)


def bootstrap_ci(x, fn, n_boot=5000, ci=0.95, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = np.array([fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    return np.nanpercentile(b, 100 * (1 - ci) / 2), np.nanpercentile(b, 100 * (1 + ci) / 2)


def panel_cv(ax):
    res = deserialize(os.path.join(fc.HAZY_DATA, "top_model_results_final", "res_dict_cd.obj"))
    comps = [("concept", i) for i in range(12)] + [("cluster", i) for i in range(12)]
    M = np.zeros((24, 24))
    for i, (a, va) in enumerate(comps):
        for j, (b, vb) in enumerate(comps):
            M[i, j] = res.get((a, va, b, vb), 0.0)
    nz = lambda A: A[A.nonzero()]
    data = [nz(M[12:, 12:]), nz(M[:12, :12]), nz(M[:12, 12:])]  # between clusters, groups, clusters & groups
    cv = np.array([cv_geometric(d) for d in data])
    ci = np.array([bootstrap_ci(d, cv_geometric) for d in data])
    ax.bar(range(3), cv, yerr=np.vstack([cv - ci[:, 0], ci[:, 1] - cv]), capsize=4, edgecolor="black",
           color=[fc.CLUSTER_COLOR, "#a8a8a8", "white"], linewidth=0.8)
    ax.set_xticks(range(3), ["Between\nclusters", "Between\ngroups", "Between\nclusters\n& groups"], fontsize=9)
    ax.set_ylabel("Coefficient of variation")
    ax.set_title("CV of cosine distances (geometric)")
    return cv, ci


def panel_frequency(ax_c, ax_g, t):
    ax_c.bar(range(12), t.cluster.value_counts().reindex(range(12), fill_value=0), color=fc.CLUSTER_COLOR, width=0.8)
    ax_g.bar(range(12), t.group.value_counts().reindex(range(12), fill_value=0), color=fc.GROUP_COLORS, width=0.8)
    for ax, name in ((ax_c, "Cluster"), (ax_g, "Group")):
        ax.set_yscale("log")
        ax.set_xticks(range(12), [str(i) for i in range(12)], fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.margins(x=0.02)
    ax_c.set_ylabel("Cells (log scale)")
    ax_g.tick_params(labelleft=False)


def panel_jaccard(ax, fig, t):
    n = np.zeros((12, 12))
    np.add.at(n, (t.cluster.to_numpy(), t.group.to_numpy()), 1)
    J = n / (n.sum(1)[:, None] + n.sum(0)[None, :] - n)
    im = ax.imshow(J, vmin=0, vmax=1, cmap="binary", origin="upper", interpolation="nearest")
    ax.set_xticks(range(12), [str(i) for i in range(12)], fontsize=8)
    ax.set_yticks(range(12), [str(i) for i in range(12)], fontsize=8)
    ax.set_xlabel("Group")
    ax.set_ylabel("Cluster")
    ax.set_title("Jaccard overlap: cluster × group")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=8)
    return J


def panel_moran(ax_c, ax_g):
    import pandas as pd

    g = pd.DataFrame.from_dict(deserialize(os.path.join(fc.HAZY_CODE, "moran_dict_final.obj")), orient="index")
    c = pd.DataFrame.from_dict(deserialize(os.path.join(fc.HAZY_CODE, "moran_dict_cluster_final.obj")), orient="index")
    for ax, df, col, name in ((ax_c, c, fc.CLUSTER_COLOR, "Clusters"), (ax_g, g, fc.GROUP_COLORS, "Groups")):
        m = df.mean()  # pandas skips NaN (population absent from a sample), as in Step7
        ax.bar(range(12), m, color=col, yerr=df.std(), capsize=3, error_kw={"elinewidth": 0.8})
        ax.axhline(m.mean(), color="k", linestyle="dashed", linewidth=1)
        ax.set_xticks(range(12), [str(i) for i in range(12)], fontsize=8)
        ax.set_title(name, fontsize=10)
    ax_c.set_ylabel("Moran's I")
    ax_g.tick_params(labelleft=False)
    return c.mean().mean(), g.mean().mean()


def main():
    t = fc.cell_table()
    keys, X = population_means()
    assert len(keys) == 24 and X.shape[1] == 34
    fig = plt.figure(figsize=(14, 10.5), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.38)
    top = gs[0].subgridspec(1, 3, width_ratios=[1.15, 1.35, 0.75], wspace=0.35)
    axA = fig.add_subplot(top[0], projection="3d")
    axB1, axB2 = fig.add_subplot(top[1]), fig.add_subplot(top[2])
    bot = gs[1].subgridspec(1, 4, width_ratios=[1.25, 0.95, 0.12, 1.25], wspace=0.35)
    fr = bot[0].subgridspec(1, 2, wspace=0.08)
    axC1, axC2 = fig.add_subplot(fr[0]), fig.add_subplot(fr[1], sharey=None)
    axC3 = fig.add_subplot(bot[1])
    mo = bot[3].subgridspec(1, 2, wspace=0.08)
    axD1 = fig.add_subplot(mo[0])
    axD2 = fig.add_subplot(mo[1], sharey=axD1)

    panel_pca(axA, keys, X)
    panel_dendrogram(axB1, keys, X)
    cv, ci = panel_cv(axB2)
    panel_frequency(axC1, axC2, t)
    axC2.set_ylim(axC1.get_ylim())
    axC1.text(1.04, 1.13, "Cell population frequency", transform=axC1.transAxes, ha="center", fontsize=12)
    J = panel_jaccard(axC3, fig, t)
    mc, mg = panel_moran(axD1, axD2)
    axD1.text(1.04, 1.13, "Mean Moran's I per cell population", transform=axD1.transAxes, ha="center", fontsize=12)
    axA.text2D(0.0, 1.08, "A", transform=axA.transAxes, fontsize=18, fontweight="bold")
    for ax, letter, dx, y in ((axB1, "B", -0.12, 1.06), (axC1, "C", -0.25, 1.12), (axD1, "D", -0.25, 1.12)):
        ax.text(dx, y, letter, transform=ax.transAxes, fontsize=18, fontweight="bold")
    os.makedirs(fc.FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fc.FIG_DIR, f"fig3_groups_vs_clusters.{ext}"), dpi=300, bbox_inches="tight")
    print(f"CV (clusters, groups, clusters&groups): {np.round(cv, 2)}; CI {np.round(ci, 2).tolist()}")
    print(f"max Jaccard {np.nanmax(J):.2f}; mean Moran's I clusters {mc:.3f}, groups {mg:.3f}")


if __name__ == "__main__":
    main()
