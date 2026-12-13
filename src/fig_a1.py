"""
Supplementary Figure 1: prospector model selection (layout: docs/.../figure-layouts/a1.png). Ports Step3-ModelBenchmark
(cells 57-58, 62-66, 75, 78, 80-85, 87-93, 123). Reads Step3's saved results; nothing is refit.
  A  every gridsearch model (circles; x = synthetic "dummy" region baselines) by median class-1 region prevalence (RP)
     and median region dispersion (MRD), colored by class-1 regional AUROC (IID regions); black X = cell-probability
     baseline (encoder + classifier); box = the selection window 0.1 <= RP <= 0.3, MRD <= 4 (Step3 cell 87)
  B  Otsu-binarized prospect maps of example sample S87 for models 373, 201, 41 (selected, boxed), 458
  C  region AUROC under size filtration for the four in-window models of Step3 cell 93
  D  kernels of models 41 (selected), 378, 166 (upper triangle: pair weights; margins: group weights)
  E  region AUROC of model 41 vs the cell-probability baseline and the best / worst synthetic baselines, with IID
     regions and with pooling; lines: full-graph max (dashed) and mean (dotted) pooling of encoder embeddings
Writes figures/figA1_model_selection.{pdf,png}.

Usage: python src/fig_a1.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize

import fig2
import fig_common as fc
from utils import deserialize, deserialize_model

SELECT = os.path.join(fc.HAZY_CODE, "model_select", "model_select_full_final.csv")
LEAKFREE_DIR = os.path.join(fc.OUT, "region_eval_leakfree")
SAMPLE_GRAPH = os.path.join(fc.HAZY_DATA, "for_ml", "for_prospect_final", f"S{fc.EXAMPLE_SAMPLE}.obj")
MAP_MODELS, LINE_MODELS, KERNEL_MODELS, SELECTED = [373, 201, 41, 458], [41, 158, 166, 378], [41, 378, 166], 41
RP_LO, RP_HI, MRD_HI = 0.1, 0.3, 4


def model_path(df, idx):
    return os.path.join(fig2.MODEL_DIR, df.loc[df.idx == idx, "model"].values[0] + ".model")


def panel_scatter(ax, df, probs):
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=df.aucs.min(), vmax=1)
    ax.grid(color="lightgray", lw=0.5)
    sns.scatterplot(x="prevs", y="disps", hue="aucs", style="style", markers={"prospected": "o", "synthetic": "X"},
                    s=40, alpha=0.35, data=df, legend=False, hue_norm=norm, palette=cmap, ax=ax)
    ax.plot(probs["prev"], probs["disp"], "kX", ms=10)
    ax.plot([RP_LO, RP_LO, RP_HI, RP_HI], [0, MRD_HI, MRD_HI, 0], color="k", lw=1.1)
    ax.axhline(MRD_HI, color="k", ls="--", lw=0.6)
    ax.axvline(RP_LO, color="k", ls="--", lw=0.6)
    for i in MAP_MODELS:
        r = df[df.idx == i].iloc[0]
        ax.annotate(str(i), (r.prevs + 0.01, r.disps + 0.15), fontsize=9)
    ax.set_xlim(-0.05, 0.9)
    ax.set_xlabel("Median class-1 region prevalence (RP)")
    ax.set_ylabel("Median class-1 region dispersion (MRD)")
    ax.set_title("Class-1 regional AUROC (IID)")
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=8)


def panel_maps(fig, spec, df):
    from utils import binarize_graph_otsu

    G = deserialize(SAMPLE_GRAPH)
    sub = spec.subgridspec(2, 2, wspace=0.02, hspace=0.05)
    for k, idx in enumerate(MAP_MODELS):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        # == test_signal.generate_hypothesis (prospect_style "equal", Otsu); test_signal needs alive_progress
        B = binarize_graph_otsu(deserialize_model(model_path(df, idx)).prospect(G))
        on = np.array([float(np.ravel(B.nodes[n]["emb"])[0]) > 0 for n in B.nodes])
        fig2._map(ax, B, np.where(on, fc.SALIENCE_COLORS[1], fc.SALIENCE_COLORS[0]), "")
        ax.text(0.98, 0.02, str(idx), transform=ax.transAxes, ha="right", va="bottom", fontsize=12,
                bbox=dict(fc="white", ec="black", lw=1) if idx == SELECTED else None)
        print(f"model {idx}: {on.mean():.1%} of S{fc.EXAMPLE_SAMPLE} cells salient")
    return fig.axes[-4]


def panel_lines(ax, df):
    cols = ["aucs", "aucs1", "aucs10", "aucs25", "aucs_sal"]
    for idx, ls in zip(LINE_MODELS, ["-", "--", "-.", ":"]):
        ax.plot(range(5), df.loc[df.idx == idx, cols].values[0], "o", ls=ls, color="k", ms=4, label=f"Model {idx}")
    ax.set_xticks(range(5), ["IID regions", "IID regions\n>1 cell", "IID regions\n>10 cells", "IID regions\n>25 cells",
                             "Pooled\ncells"], fontsize=7.5)
    ax.grid(color="lightgray", lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Region AUROC with size filtration")


def panel_scatter_eval(ax):
    """Panel E: Leak-free Region AUROC vs. median class-1 region prevalence (% biopsy flagged)."""
    from matplotlib.lines import Line2D

    ev = pd.read_csv(os.path.join(LEAKFREE_DIR, "pareto_compactness_and_region_eval.csv"))
    sz = pd.read_csv(os.path.join(LEAKFREE_DIR, "size_curve_leakfree.csv"))
    m41 = ev[(ev["name"] == "idx41_K12_r5_sign") & (ev["feature"] == "emb")].iloc[0]
    cp = ev[(ev["name"] == "cellprob_gt0.5") & (ev["feature"] == "emb")].iloc[0]
    r1k = sz[(sz["feature"] == "emb") & (sz["pool"] == "max") & (sz["size"] == "1000")].iloc[0]
    fg_max = sz[(sz["feature"] == "emb") & (sz["pool"] == "max") & (sz["size"] == "full_graph")].iloc[0]
    fg_mean = sz[(sz["feature"] == "emb") & (sz["pool"] == "mean") & (sz["size"] == "full_graph")].iloc[0]

    # Selection compactness window (10-30% RP)
    ax.axvspan(10, 30, color="#efefef", zorder=0)
    ax.axvline(10, color="#999999", ls="--", lw=0.7, zorder=1)
    ax.axvline(30, color="#999999", ls="--", lw=0.7, zorder=1)
    ax.text(20, 0.706, "Selection window (10–30%)", ha="center", va="bottom",
            fontsize=6.5, color="#555555", zorder=2)

    # Full-graph reference lines
    ax.axhline(fg_max.auroc_leakfree_mean, color="#888888", ls="--", lw=1.0, zorder=1)
    ax.axhline(fg_mean.auroc_leakfree_mean, color="#888888", ls=":", lw=1.0, zorder=1)
    ax.text(56, fg_max.auroc_leakfree_mean + 0.004, f"Full-graph max ({fg_max.auroc_leakfree_mean:.3f})",
            ha="center", va="bottom", fontsize=6.7, color="#555555")
    ax.text(56, fg_mean.auroc_leakfree_mean - 0.005, f"Full-graph mean ({fg_mean.auroc_leakfree_mean:.3f})",
            ha="center", va="top", fontsize=6.7, color="#555555")

    rp_m41 = m41.c1_rp_median * 100.0   # 21.9%
    rp_cp = cp.c1_rp_median * 100.0     # 86.1%

    # Plot points with small horizontal offsets inside each method column so error bars never collide
    pts = [
        # (x, mean, sd, marker, mec, mfc, label_xy_offset, va, ha)
        # Prospector (model 41, RP 21.9%, c0 14.9%)
        (rp_m41 - 2.4, m41.asym_pooled_mean, m41.asym_pooled_sd, "^", "#111111", "#111111", (-2.6, 0.000), "center", "right"),
        (rp_m41 - 2.4, m41.asym_prosp_mean,  m41.asym_prosp_sd,  "o", "#111111", "#111111", (-2.6, 0.000), "center", "right"),
        (rp_m41 + 1.0, m41.sym_pooled_mean,  m41.sym_pooled_sd,  "^", "#111111", "white",   (-2.4, 0.000), "center", "right"),
        (rp_m41 + 1.0, m41.sym_prosp_mean,   m41.sym_prosp_sd,   "o", "#111111", "white",   (-2.4, 0.000), "center", "right"),
        # Size-matched / 1k-cell random baselines at Prospector scale
        (rp_m41 + 5.2, r1k.auroc_leakfree_mean, r1k.auroc_leakfree_sd, "^", "#666666", "#b8b8b8", (2.6, 0.000), "center", "left"),
        (rp_m41 + 5.2, m41.matched_rand_mean,   m41.matched_rand_sd,   "o", "#666666", "#b8b8b8", (2.6, 0.000), "center", "left"),
        # Encoder + Classifier (cellprob > 0.5, RP 86.1%, c0 38.0%)
        (rp_cp - 2.0, cp.asym_pooled_mean, cp.asym_pooled_sd, "^", "#111111", "#111111", (-2.6, 0.004), "bottom", "right"),
        (rp_cp - 2.0, cp.asym_prosp_mean,  cp.asym_prosp_sd,  "o", "#111111", "#111111", (-2.6, 0.000), "center", "right"),
        (rp_cp + 1.8, cp.sym_pooled_mean,  cp.sym_pooled_sd,  "^", "#111111", "white",   (2.6, -0.004), "top",    "left"),
        (rp_cp + 1.8, cp.sym_prosp_mean,   cp.sym_prosp_sd,   "o", "#111111", "white",   (2.6,  0.000), "center", "left"),
    ]

    for x, y, sd, mk, mec, mfc, (dx, dy), va, ha in pts:
        ax.errorbar([x], [y], yerr=[sd], fmt=mk, color=mec, mfc=mfc, mec=mec,
                    ms=6.5, mew=1.2, capsize=2.4, lw=1.0, zorder=4)
        ax.text(x + dx, y + dy, f"{y:.3f}", fontsize=6.8, color="#222222",
                ha=ha, va=va, zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.72, pad=0.3))

    # Full-graph max marker at x=100%
    ax.errorbar([100.0], [fg_max.auroc_leakfree_mean], yerr=[fg_max.auroc_leakfree_sd],
                fmt="D", color="#555555", mfc="#b8b8b8", mec="#555555",
                ms=5.5, mew=1.0, capsize=2.2, lw=0.9, zorder=4)

    # Column header annotations (method + RP + class-0 false-positive rate)
    ax.text(rp_m41, 1.050, f"Prospector (model 41)\nRP {rp_m41:.0f}% · c₀ {m41.c0_rate*100:.0f}%",
            ha="center", va="top", fontsize=7.6, fontweight="bold", color="#111111",
            bbox=dict(fc="white", ec="#cccccc", lw=0.7, pad=2.0))
    ax.text(rp_cp - 1.0, 1.050, f"Encoder + classifier\nRP {rp_cp:.0f}% · c₀ {cp.c0_rate*100:.0f}%",
            ha="center", va="top", fontsize=7.6, fontweight="bold", color="#333333",
            bbox=dict(fc="white", ec="#cccccc", lw=0.7, pad=2.0))

    # Clean legend in the open middle region
    handles = [
        Line2D([0], [0], marker="o", color="w", mfc="#111111", mec="#111111", ms=6, label="IID regions (asym.)"),
        Line2D([0], [0], marker="^", color="w", mfc="#111111", mec="#111111", ms=6, label="Pooled salient (asym.)"),
        Line2D([0], [0], marker="o", color="w", mfc="white",   mec="#111111", ms=6, mew=1.2, label="IID regions (sym.)"),
        Line2D([0], [0], marker="^", color="w", mfc="white",   mec="#111111", ms=6, mew=1.2, label="Pooled salient (sym.)"),
        Line2D([0], [0], marker="o", color="w", mfc="#b8b8b8", mec="#666666", ms=6, label="Random (matched / 1k)"),
        Line2D([0], [0], marker="D", color="w", mfc="#b8b8b8", mec="#555555", ms=5.5, label="Full-graph max (100%)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.02),
              frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=6.8,
              ncol=1, handletextpad=0.5, borderpad=0.45, labelspacing=0.35)

    ax.set_xlim(2, 105)
    ax.set_ylim(0.70, 1.065)
    ax.set_xticks([10, 20, 30, 50, 70, 86, 100])
    ax.set_xticklabels(["10%", "20%", "30%", "50%", "70%", "86%", "100%"], fontsize=8)
    ax.set_xlabel("Median class-1 region prevalence (% of biopsy flagged)", fontsize=9)
    ax.set_ylabel("Leak-free region AUROC (± s.d.)", fontsize=9)
    ax.set_title("Leak-free region AUROC vs. localization (Encoder 512d)", fontsize=9.8, fontweight="bold", pad=6)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    print(f"Prospector (RP={rp_m41:.1f}%, c0={m41.c0_rate*100:.1f}%): "
          f"IID asym={m41.asym_prosp_mean:.3f}, sym={m41.sym_prosp_mean:.3f}, rand={m41.matched_rand_mean:.3f}; "
          f"Pooled asym={m41.asym_pooled_mean:.3f}, sym={m41.sym_pooled_mean:.3f}, rand1k={r1k.auroc_leakfree_mean:.3f}")
    print(f"Classifier (RP={rp_cp:.1f}%, c0={cp.c0_rate*100:.1f}%): "
          f"IID asym={cp.asym_prosp_mean:.3f}, sym={cp.sym_prosp_mean:.3f}; "
          f"Pooled asym={cp.asym_pooled_mean:.3f}, sym={cp.sym_pooled_mean:.3f}")


def main():
    df = pd.read_csv(SELECT, index_col=0)
    probs = deserialize(os.path.join(fc.HAZY_CODE, "prob_stat_dict.obj"))
    probs = {**probs, "prev": np.median(probs["prev"]), "disp": np.median(probs["disp"])}  # Step3 c58: one point
    assert model_path(df, SELECTED).endswith("k12_r5_alpha10000000000.0000_tau1.00_lamnan.model")  # the paper's model

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], width_ratios=[1, 1.15, 1], hspace=0.3, wspace=0.25)
    axA = fig.add_subplot(gs[0, 0])
    panel_scatter(axA, df, probs)
    axB = panel_maps(fig, gs[0, 1], df)
    axC = fig.add_subplot(gs[0, 2])
    panel_lines(axC, df)
    bottom = gs[1, :].subgridspec(1, 2, width_ratios=[2, 1.35], wspace=0.16)
    sub = bottom[0].subgridspec(1, 3, wspace=0.3)
    axD = []
    for k, idx in enumerate(KERNEL_MODELS):
        ax, _ = fig2.panel_kernel_matrix(fig, sub[k], deserialize_model(model_path(df, idx)))
        ax.set_aspect("auto")  # keep rows aligned with the margin bars
        fig.axes[-2].set_title(f"Model {idx}", fontsize=10)  # the top-margin axis carries the title
        axD.append(ax)
    axE = fig.add_subplot(bottom[1])
    panel_scatter_eval(axE)
    for ax, letter, dy in ((axA, "A", 1.06), (axB, "B", 1.06), (axC, "C", 1.06), (axD[0], "D", 1.22), (axE, "E", 1.08)):
        ax.text(-0.14 if letter == "E" else -0.18, dy, letter, transform=ax.transAxes, fontsize=18, fontweight="bold")
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA1_model_selection.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
