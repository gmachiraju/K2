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
SAMPLE_GRAPH = os.path.join(fc.HAZY_DATA, "for_ml", "for_prospect_final", f"S{fc.EXAMPLE_SAMPLE}.obj")
MAP_MODELS, LINE_MODELS, KERNEL_MODELS, SELECTED = [373, 201, 41, 458], [41, 158, 166, 378], [41, 378, 166], 41
DUMMY = {"aucs": ("dummy_500-1000_25", "dummy_50-100_3"), "aucs_sal": ("dummy_1-1000_25", "dummy_1-200_3")}  # Step3 c75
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


def panel_bars(axs, df, probs, pools):
    sel = df[df.idx == SELECTED].iloc[0]
    labels = ["Encoder\n+prospector", "Encoder\n+classifier", "Random\n(best)", "Random\n(worst)"]
    for ax, metric, pkey, title in ((axs[0], "aucs", "auc_score", "Region AUROC\nwith IID regions"),
                                    (axs[1], "aucs_sal", "auc_score_sal", "Region AUROC\nwith pooling")):
        vals = [sel[metric], probs[pkey][0]] + [df.loc[df.model == m, metric].values[0] for m in DUMMY[metric]]
        bars = ax.bar(range(4), vals, color=["k", "lightgray", "lightgray", "lightgray"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(4), labels, fontsize=7, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=10)
        print(f"{title.replace(chr(10), ' ')}: " + ", ".join(f"{v:.3f}" for v in vals))
    axs[1].axhline(pools["max"][0], color="darkgray", ls="--", lw=1.5)
    axs[1].axhline(pools["mean"][0], color="darkgray", ls=":", lw=1.5)


def main():
    df = pd.read_csv(SELECT, index_col=0)
    probs = deserialize(os.path.join(fc.HAZY_CODE, "prob_stat_dict.obj"))
    probs = {**probs, "prev": np.median(probs["prev"]), "disp": np.median(probs["disp"])}  # Step3 c58: one point
    pools = {s: deserialize(os.path.join(fc.HAZY_CODE, f"full-pool-{s}.results")) for s in ("max", "mean")}
    assert model_path(df, SELECTED).endswith("k12_r5_alpha10000000000.0000_tau1.00_lamnan.model")  # the paper's model

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], width_ratios=[1, 1.15, 1], hspace=0.3, wspace=0.25)
    axA = fig.add_subplot(gs[0, 0])
    panel_scatter(axA, df, probs)
    axB = panel_maps(fig, gs[0, 1], df)
    axC = fig.add_subplot(gs[0, 2])
    panel_lines(axC, df)
    bottom = gs[1, :].subgridspec(1, 2, width_ratios=[2, 1.3], wspace=0.15)
    sub = bottom[0].subgridspec(1, 3, wspace=0.3)
    axD = []
    for k, idx in enumerate(KERNEL_MODELS):
        ax, _ = fig2.panel_kernel_matrix(fig, sub[k], deserialize_model(model_path(df, idx)))
        ax.set_aspect("auto")  # keep rows aligned with the margin bars
        fig.axes[-2].set_title(f"Model {idx}", fontsize=10)  # the top-margin axis carries the title
        axD.append(ax)
    subE = bottom[1].subgridspec(1, 2, wspace=0.25)
    axE = [fig.add_subplot(subE[0]), fig.add_subplot(subE[1])]
    panel_bars(axE, df, probs, pools)
    for ax, letter, dy in ((axA, "A", 1.06), (axB, "B", 1.06), (axC, "C", 1.06), (axD[0], "D", 1.22), (axE[0], "E", 1.1)):
        ax.text(-0.18, dy, letter, transform=ax.transAxes, fontsize=18, fontweight="bold")
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA1_model_selection.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
