"""
Supplementary Figure 3: volcano plots per cell group (layout: docs/.../figure-layouts/a3.png). Ports Step5 cell 57.
Salient cells of each group vs all non-salient cells: log2 fold change of means and Welch's t-test with BH-FDR within
the group; significant = p_adj < 0.05 and |log2FC| >= log2 1.5 (red: up, blue: down). Reads the per-group statistics
cached by src/plot_group_coef_heatmap.py (outputs/volcano_stats_by_group.csv), which reproduce Step5's exactly.
-log10(p_adj) is capped at the smallest positive double (p_adj = 0 -> ~323), as Step5.
Writes figures/figA3_volcano.{pdf,png}.

Usage: python src/fig_a3.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_common as fc

STATS = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs/volcano_stats_by_group.csv"
ALPHA, FC = 0.05, np.log2(1.5)
UP, DOWN = "#c8312b", "#2d6db5"
NICE = {"AREA_CELL": "AREA CELL", "MAJORAXISLENGTH": "MAJOR AXIS\nLENGTH", "MINORAXISLENGTH": "MINOR AXIS\nLENGTH",
        "PHISTONEH3": "PHISTONE H3", "BETA_TUBULIN": "BETA\nTUBULIN", "BETA_CATENIN": "BETA\nCATENIN", "CYCLIN_B": "CYCLIN B"}


def human(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e3 else str(n)


def main():
    st = pd.read_csv(STATS)
    st["x"] = st.log2fc.abs()
    st["y"] = -np.log10(st.p_adj.clip(lower=np.nextafter(0, 1), upper=1))
    assert (st.sig == ((st.p_adj < ALPHA) & (st.x >= FC))).all(), "cached sig flag disagrees with the thresholds"
    fig, axs = plt.subplots(3, 4, figsize=(14, 10.5), gridspec_kw={"hspace": 0.38, "wspace": 0.22})
    for g, ax in zip(range(12), axs.ravel()):
        d = st[st.group == g]
        ns = d[~d.sig]
        ax.scatter(ns.x, ns.y, s=10, color="#8a8a8a", alpha=0.7, lw=0)
        sig = d[d.sig].sort_values(["y", "x"], ascending=False)  # top-right point -> top label: fewer crossings
        xmax = max(d.x.max() * 1.08, FC * 1.3)
        for k, (_, r) in enumerate(sig.iterrows()):  # labels stacked down the right half, joined by a leader line
            c = UP if r.log2fc > 0 else DOWN
            ax.scatter(r.x, r.y, s=16, color=c, zorder=3)
            ty = 0.78 - 0.12 * k  # below the p_adj = 0 ceiling, where most points sit
            ax.annotate(NICE.get(r.feature, r.feature), (r.x, r.y), xytext=(0.97, ty), textcoords="axes fraction",
                        ha="right", va="center", fontsize=7.5, color=c,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.6, shrinkA=0, shrinkB=3))
        ax.axhline(-np.log10(ALPHA), ls="--", lw=1, color="black")
        ax.axvline(FC, ls="--", lw=1, color="black")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-10, 345)
        ax.set_title(f"Group {g}: salient n={human(int(d.n_case.iloc[0]))}", fontsize=10)
        ax.tick_params(labelsize=8)
        if g >= 8:
            ax.set_xlabel("|log2 fold change|", fontsize=9)
        if g % 4 == 0:
            ax.set_ylabel("-log10(FDR-adjusted p)", fontsize=9)
        print(f"group {g}: {len(sig)} significant: {', '.join(sig.feature)}")
    fig.suptitle(f"Salient cells of each group vs all non-salient cells (n={human(int(st.n_ctrl.iloc[0]))})",
                 fontsize=14, y=0.95)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA3_volcano.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
