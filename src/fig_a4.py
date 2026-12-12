"""
Supplementary Figure 4: feature sufficiency per cell group (layout: docs/.../figure-layouts/a4.png).
Ports Step9's AIC-vs-k plots: for each group's one-vs-rest model, features are added in order of coefficient mass;
outputs/aic_concept{g}.obj holds (threshold, k, AIC) per mass threshold (g = -1: non-salient). Per k the max AIC is
kept (feature_selection.aggregate_max_aic_per_k), AIC is min-max rescaled, and the selected k is the elbow rule of
feature_selection.plot_max_aic_per_k_rescaled_elbowed (first slope < -1 among thresholds > 0.5, else the steepest).
  A  groups 0, 2, 4, 5, 6, 7      B  group 8 (likely staining artifact) and the non-salient population
Writes figures/figA4_aic.{pdf,png}.

Usage: python src/fig_a4.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")
sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio")  # feature_selection.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import fig_common as fc
from feature_shortlist import elbow_k
from utils import deserialize

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
LAYOUT = [[0, 2, 4, 8], [5, 6, 7, -1]]  # column 4 = panel B
INK, MUTED = "#222222", "#52514e"  # axes; each panel draws in its group color (Fig. 2), non-salient gray


def main():
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5), gridspec_kw={"wspace": 0.42, "hspace": 0.38})
    for r, row in enumerate(LAYOUT):
        for c, g in enumerate(row):
            k_sel, agg = elbow_k(deserialize(os.path.join(OUT, f"aic_concept{g}.obj")))
            ks = np.array([d["k"] for d in agg])
            aic = np.array([d["aic"] for d in agg])
            thr = np.array([d["threshold"] for d in agg], dtype=float)
            scaled = (aic - aic.min()) / (aic.max() - aic.min())
            ax = axs[r, c]
            col = "#7f7f7f" if g == -1 else fc.GROUP_COLORS[g]
            ax.plot(ks, scaled, "o-", color=col, ms=4, lw=1.8)  # solid: AIC
            ax.set_ylabel("Rescaled AIC (solid; 0 = best)", color=MUTED, fontsize=8)
            ax.tick_params(axis="y", colors=MUTED, labelsize=8)
            ax.tick_params(axis="x", labelsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(color="#dddddd", lw=0.6)
            ax2 = ax.twinx()
            ax2.plot(ks, thr, "x--", color=col, ms=4, lw=1.3)  # dashed: mass threshold
            ax2.set_ylim(-0.05, 1.05)
            ax2.set_ylabel("Mass threshold (dashed)", color=MUTED, fontsize=8)
            ax2.tick_params(axis="y", colors=MUTED, labelsize=8)
            if k_sel is not None:
                ax.axvline(k_sel, color=INK, ls=":", lw=1.4)
            ax.set_ylim(-0.05, 1.05)
            ax.set_title("Non-salient cells" if g == -1 else f"Cell group {g}", fontsize=10)
            if r == 1:
                ax.set_xlabel("Number of features (k)", fontsize=9)
            print(f"group {g}: k range {ks.min()}-{ks.max()}, selected k = {k_sel}")
    for ax, letter in ((axs[0, 0], "A"), (axs[0, 3], "B")):
        ax.text(-0.3, 1.1, letter, transform=ax.transAxes, fontsize=18, fontweight="bold", va="bottom")
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA4_aic.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
