"""
Figure 5: regional coupling between group probabilities and cell features. Ports Step11-Detectors.ipynb
cells 34-44 (layout: docs/.../figure-layouts/fig5.png).

Inputs: one matrix per sample at /oak/stanford/groups/paragm/gautam/outputs/<sample>.mat (Step11 cell 31): the
Pearson r, over hexbins, between hexbin-pooled probabilities of the 13-way multi-class logistic model (Prob_-1 =
non-salient, Prob_0..11 = salient groups) and hexbin-pooled MinMax-scaled features (34). Here: mean over samples,
clustered (average linkage, correlation distance) on rows and columns; bold = s.d. across samples > 0.3.
Writes figures/fig5_coupling.{pdf,png}.

Usage: python src/fig5.py
"""
import glob
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import fig_common as fc
from utils import deserialize

MAT_DIR = "/oak/stanford/groups/paragm/gautam/outputs"
STD_THRESH = 0.3


def group_label(prob_col):
    g = prob_col.split("_", 1)[1]
    return "Non-salient" if g == "-1" else f"Group {g}"


def main():
    paths = sorted(glob.glob(os.path.join(MAT_DIR, "*.mat")))
    mats = [deserialize(p) for p in paths]
    rows, cols = mats[0].index, mats[0].columns
    assert all(m.index.equals(rows) and m.columns.equals(cols) for m in mats), "per-sample matrices not aligned"
    stack = np.stack([m.to_numpy() for m in mats])
    assert np.isfinite(stack).all()
    mean = pd.DataFrame(stack.mean(0), index=[group_label(r) for r in rows], columns=cols)
    std = pd.DataFrame(stack.std(0), index=mean.index, columns=cols)  # np.std (ddof=0), as Step11
    print(f"{len(mats)} samples; {(std.to_numpy() > STD_THRESH).sum()} of {std.size} entries with s.d. > {STD_THRESH}")

    g = sns.clustermap(mean, method="average", metric="correlation", cmap="coolwarm", vmin=-1, vmax=1,
                       linewidths=0.5, linecolor="gray", figsize=(20, 10), dendrogram_ratio=(0.06, 0.12),
                       cbar_pos=(0.015, 0.83, 0.012, 0.13), cbar_kws={"label": "mean Pearson r", "ticks": [-1, -0.5, 0, 0.5, 1]})
    g.cax.yaxis.set_label_position("left")  # ticks stay on the right
    m_ord, s_ord = mean.loc[g.data2d.index, g.data2d.columns], std.loc[g.data2d.index, g.data2d.columns]
    ax = g.ax_heatmap
    for i in range(m_ord.shape[0]):
        for j in range(m_ord.shape[1]):
            ax.text(j + 0.5, i + 0.5, f"{m_ord.iat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    fontweight="bold" if s_ord.iat[i, j] > STD_THRESH else "normal")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=10)
    ax.set_xlabel("Cell feature (hexbin mean)", fontsize=12)
    ax.set_ylabel("Group probability (hexbin mean)", fontsize=12)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"fig5_coupling.{ext}")
        g.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
