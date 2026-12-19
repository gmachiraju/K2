"""
Figure 2: overview of the prospector's cell groups. Ports Step6 (A, D), Step4 (B, C, E) and
K2Model.plot_graph_view / plot_matrix_view (C) into one layout (docs/.../figure-layouts/fig2.png).
  A  example sample (S87, Step6; --sample to change): cells by annotated cell type and by group; one hexbin map per group
     (a bin is colored if it holds at least one cell of the group; gridsize 30, as visualize_cell_hexbin;
     groups absent from the sample stay gray -- visualize_cell_hexbin's all-zero color scale filled them)
  B  mean group and group-pair frequencies per class for the terms passing Welch t-test + BH-FDR 0.05
     (X_raw.npy / y_raw.npy, Step4 cell 27), +/- s.e.m.
  C  the tuned kernel as a circular graph (edges: pair weights; rings: group weights; red +, blue -;
     width ~ |weight|), its top positive weights, and as a matrix with marginal group weights
  D  example sample: salient cells, and salient cells colored by their group
  E  class-1 cells (salience is stored only for class 1): cell type, group and salience cross-tabs
Writes figures/fig2_cell_groups.{pdf,png}.

Usage: python src/fig2.py [--sample 87]
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib import colors
from matplotlib.collections import LineCollection
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

import fig_common as fc
from utils import deserialize, deserialize_model

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
MODEL_SELECT = os.path.join(fc.HAZY_CODE, "model_select", "model_select_filtered_final.csv")
MODEL_DIR = os.path.join(fc.HAZY_CODE, "gridsearch_results_final", "k2models")
MODEL_IDX = 41  # Step4's selected configuration
SPRITES = os.path.join(fc.HAZY_DATA, "top_model_results_final", "old_top_model_results_final")


def load_model():
    df = pd.read_csv(MODEL_SELECT)
    return deserialize_model(os.path.join(MODEL_DIR, df.loc[df["idx"] == MODEL_IDX, "model"].values[0] + ".model"))


def example_graph(sid):
    return deserialize(os.path.join(fc.GRAPHS_DIR, f"S{sid}_joint_concept.obj"))  # class-1 graphs carry `salient`


def _map(ax, G, node_colors, title, edges=True):
    xy = np.array([G.nodes[n]["center_coord"] for n in G.nodes])
    if edges:
        segs = [(G.nodes[i]["center_coord"], G.nodes[j]["center_coord"]) for i, j in G.edges]
        ax.add_collection(LineCollection(segs, colors=(0.55, 0.55, 0.55, 0.14), linewidths=0.06, zorder=1))
    ax.scatter(xy[:, 0], xy[:, 1], s=2.5, c=node_colors, linewidths=0, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)


def _hexbin(ax, G, g):
    xy = np.array([G.nodes[n]["center_coord"] for n in G.nodes])
    vals = np.array([1 if G.nodes[n]["concept"] == g else 0 for n in G.nodes])
    cmap = colors.LinearSegmentedColormap.from_list("c", [fc.GROUP_CMAP(np.nan), fc.GROUP_COLORS[g]], N=100)
    ax.hexbin(xy[:, 0], xy[:, 1], C=vals, gridsize=30, cmap=cmap, reduce_C_function=lambda x: np.mean(x) > 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(str(g), fontsize=8, pad=1)


def panel_frequencies(ax, model):
    X = np.load(os.path.join(SPRITES, "X_raw.npy"))
    y = np.load(os.path.join(SPRITES, "y_raw.npy")).astype(int)
    species = [str(s) for s in model.w_hmap.keys()]
    assert X.shape[1] == len(species)
    X0, X1 = X[y == 0], X[y == 1]
    _, p, _, _ = multipletests(ttest_ind(X0, X1, axis=0, equal_var=False, nan_policy="omit")[1], alpha=0.05, method="fdr_bh")
    sig = p < 0.05
    m0, m1 = X0[:, sig].mean(0), X1[:, sig].mean(0)
    sem = lambda A: np.nan_to_num(A.std(0, ddof=1) / np.sqrt(len(A)))
    err = lambda m, s: np.vstack([np.minimum(s, np.clip(m - 1e-12, 0, None)), s])  # keep log-scale bars > 0
    x = np.arange(sig.sum())
    for off, m, A, c, lab in (
        (-0.2, m0, X0[:, sig], fc.CLASS_COLORS[0], "class 0 (<5-yr survival)"),
        (0.2, m1, X1[:, sig], fc.CLASS_COLORS[1], "class 1 (≥5-yr survival)"),
    ):
        ax.bar(x + off, np.maximum(m, 1e-12), 0.4, color=c, label=lab, yerr=err(m, sem(A)), capsize=2,
               error_kw={"elinewidth": 0.8})
    ax.set_xticks(x, [s for s, k in zip(species, sig) if k], fontsize=9)
    ax.set_yscale("log")
    ax.margins(x=0.01)
    ax.legend(loc="upper left", ncols=2, fontsize=9, frameon=False)
    ax.set_ylabel("Mean frequency per sample")
    ax.set_title(f"Mean frequency of groups and group co-occurrences ({sig.sum()}/{len(species)} significant, FDR < 0.05)")
    return int(sig.sum()), len(species)


def kernel_matrix(model):
    G = model.w_hgraph
    k = G.number_of_nodes()
    M = np.array([[G[i][j]["e_weight"] for j in range(k)] for i in range(k)])
    nw = np.array([G.nodes[i]["n_weight"] for i in range(k)])
    return M, nw


def panel_kernel_graph(ax, model):
    M, nw = kernel_matrix(model)
    G = model.w_hgraph
    pos = nx.circular_layout(G)
    emax = np.abs(M).max()
    for i, j in G.edges:
        w = M[i, j]
        if w == 0 or i == j:
            continue
        (x0, y0), (x1, y1) = pos[i], pos[j]
        ax.plot([x0, x1], [y0, y1], color=fc.CLASS1_COLOR if w > 0 else fc.CLASS0_COLOR,
                lw=3 * abs(w) / emax, alpha=0.65, zorder=1)
    nmax = np.abs(nw).max()
    for i in G.nodes:
        x, y = pos[i]
        ax.scatter(x, y, s=180, color=fc.GROUP_COLORS[i], edgecolor="black", linewidth=0.5, zorder=3)
        if nw[i] != 0:  # ring: group weight (self-pair weights are on the matrix diagonal)
            ax.scatter(x, y, s=520, facecolor="none", edgecolor=fc.CLASS1_COLOR if nw[i] > 0 else fc.CLASS0_COLOR,
                       linewidth=0.5 + 2.5 * abs(nw[i]) / nmax, zorder=2)
        ax.text(x, y, str(i), ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Kernel (graph)")


def panel_kernel_table(ax, model, n=7):
    pos = sorted(((k, v) for k, v in model.w_hmap.items() if v > 0), key=lambda kv: -kv[1])[:n]
    ax.axis("off")
    tb = ax.table(cellText=[[str(k), f"{v:.3f}"] for k, v in pos], colLabels=["Group(s)", "Weight"],
                  loc="center", cellLoc="center", edges="horizontal")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.3)
    return pos


def panel_kernel_matrix(fig, spec, model):
    M, nw = kernel_matrix(model)
    k = len(nw)
    sub = spec.subgridspec(2, 2, width_ratios=[12, 1.6], height_ratios=[1.6, 12], wspace=0.03, hspace=0.03)
    ax, top, right = fig.add_subplot(sub[1, 0]), fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 1])
    lim = np.abs(M).max()
    Mu = np.where(np.tril(np.ones_like(M), k=-1).astype(bool), np.nan, M)  # upper triangle, as plot_matrix_view
    im = ax.imshow(Mu, cmap=fc.OUTCOME_CMAP, vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_xticks(range(k), [str(i) for i in range(k)], fontsize=8)
    ax.set_yticks(range(k), [str(i) for i in range(k)], fontsize=8)
    for s in ax.spines.values():
        s.set_linewidth(1.5)
    cols = fc.GROUP_COLORS[:k]
    top.bar(range(k), np.abs(nw), color=cols)
    right.barh(range(k), np.abs(nw), color=cols)
    for i, w in enumerate(nw):
        if w != 0:
            c = fc.CLASS1_COLOR if w > 0 else fc.CLASS0_COLOR
            top.text(i, abs(w), f"{w:.2f}", ha="center", va="bottom", fontsize=7, color=c)
            right.text(abs(w), i, f" {w:.2f}", ha="left", va="center", fontsize=7, color=c)
    top.set_xlim(-0.5, k - 0.5)
    right.set_ylim(k - 0.5, -0.5)
    for a in (top, right):
        a.axis("off")
    top.set_title("Kernel (matrix)")
    return ax, im


def panel_population(fig, spec, t1):
    t1 = t1.assign(salience=np.where(t1.salient.notna(), "salient", "non-salient"),
                   cell_type=t1.cell_type.astype(int).astype(str))
    sub = spec.subgridspec(3, 2, hspace=0.55, wspace=0.55)
    specs = [("salience", "cell_type", fc.CELL_TYPE_COLORS, "% cell type vs. salience"),
             ("group", "cell_type", fc.CELL_TYPE_COLORS, "% cell type per group"),
             ("cell_type", "group", fc.GROUP_COLORS, "% group per cell type"),
             ("salience", "group", fc.GROUP_COLORS, "% group vs. salience"),
             ("cell_type", "salience", fc.SALIENCE_COLORS, "% salience per cell type"),
             ("group", "salience", fc.SALIENCE_COLORS, "% salience per group")]
    axes = []
    for i, (row, col, cols, title) in enumerate(specs):
        ax = fig.add_subplot(sub[i // 2, i % 2])
        pct = pd.crosstab(t1[row], t1[col], normalize="index") * 100
        bottom = np.zeros(len(pct))
        for j, c in enumerate(pct.columns):
            ax.bar(range(len(pct)), pct[c], bottom=bottom, color=cols[j], width=0.8 if len(pct) > 2 else 0.6, label=str(c))
            bottom += pct[c].to_numpy()
        ax.set_xticks(range(len(pct)), [str(v) for v in pct.index], fontsize=7 if len(pct) > 2 else 8)
        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=9)
        if i in (0, 3, 4):  # one legend per encoding (cell type, group, salience), right of its first panel
            ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left", handlelength=1,
                      title={"cell_type": "Cell type", "group": "Group", "salience": "Salience"}[col], title_fontsize=6)
        axes.append(ax)
    return axes


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=fc.EXAMPLE_SAMPLE, help="class-1 example tissue for A and D")
    p.add_argument("--suffix", default="", help="appended to the output name (e.g. for previews)")
    args = p.parse_args()
    model = load_model()
    G = example_graph(args.sample)
    t = fc.cell_table()
    t1 = t[t.label == 1]
    # self-check: the example graph agrees with the cached table, and the model is the pipeline's
    ex = t[t.sample_id == args.sample].set_index("node")
    assert all(ex.at[n, "group"] == G.nodes[n]["concept"] for n in list(G.nodes)[:500])
    assert np.isclose(kernel_matrix(model)[0], kernel_matrix(model)[0].T).all()

    fig = plt.figure(figsize=(17, 14.5), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 2.4], hspace=0.12)
    top = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 3.1, 2.1], wspace=0.05)
    axA1, axA2 = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    hx = top[2].subgridspec(2, 6, wspace=0.02, hspace=0.12)
    axH = [fig.add_subplot(hx[g // 6, g % 6]) for g in range(12)]
    dsp = top[3].subgridspec(1, 2, wspace=0.05)
    axD1, axD2 = fig.add_subplot(dsp[0]), fig.add_subplot(dsp[1])
    low = gs[1].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.12)
    left = low[0].subgridspec(2, 1, height_ratios=[0.6, 1.6], hspace=0.28)
    axB = fig.add_subplot(left[0])
    cs = left[1].subgridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1.3, 1], wspace=0.08, hspace=0.0)
    axCg, axCt = fig.add_subplot(cs[0, 0]), fig.add_subplot(cs[1, 0])

    ct = {n: G.nodes[n]["cell_type"] for n in G.nodes}
    _map(axA1, G, [fc.CELL_TYPE_COLORS[int(ct[n]) - 1] for n in G.nodes], "Cell type")
    _map(axA2, G, [fc.GROUP_COLORS[G.nodes[n]["concept"]] for n in G.nodes], "Cell group")
    for g, ax in enumerate(axH):
        _hexbin(ax, G, g)
    sal = [G.nodes[n]["salient"] for n in G.nodes]
    _map(axD1, G, [fc.SALIENCE_COLORS[int(s == s)] for s in sal], "Cell salience")
    _map(axD2, G, [fc.GROUP_COLORS[int(s)] if s == s else "lightgray" for s in sal], "Cell salience & group")
    n_sig, n_terms = panel_frequencies(axB, model)
    panel_kernel_graph(axCg, model)
    top_w = panel_kernel_table(axCt, model)
    axM, _ = panel_kernel_matrix(fig, cs[:, 1], model)
    axE = panel_population(fig, low[1], t1)

    for ax, letter, x, y in ((axA1, "A", -0.05, 1.12), (axD1, "D", -0.05, 1.12), (axB, "B", -0.06, 1.1),
                             (axCg, "C", -0.08, 1.0), (axE[0], "E", -0.55, 1.18)):
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=18, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fc.FIG_DIR, f"fig2_cell_groups{args.suffix}.{ext}"), dpi=300, bbox_inches="tight")
    print(f"B: {n_sig}/{n_terms} terms significant; C top weights: {top_w}")


if __name__ == "__main__":
    main()
