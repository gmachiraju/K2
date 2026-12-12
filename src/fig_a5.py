"""
Supplementary Figure 5: per-group feature short-lists (Table 1) and the cohort-wide short-list (Table 2). Keeps the dot
and group-color elements of the former short-list figure (its joint AIC panel was dropped: Fig. A4 shows the same curves,
now in group colors).
     groups (rows, Table 1 order, colored as in Fig. 2) x features (columns: the cohort short-list by tier, then the
     other features short-listed for some group). Filled dot: short-listed for the group (>= 2 of 3 analyses agree,
     group_shortlist.py); ring: one analysis only; red higher / blue lower in the group's salient cells; larger dot:
     all three agree. Gray ring: the analyses disagree in sign.
Writes figures/figA5_shortlists.{pdf,png}.

Usage: python src/fig_a5.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import fig_common as fc

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
ROWS = [0, 6, 11, 2, 10, 3, 9, 5, 4, 7, 1, 8]  # Table 1 order: epithelial, then non-epithelial
N_EPI = 7
UP, DOWN, MIXED = "#c8312b", "#2d6db5", "#9a9a9a"  # as Fig. A3 / Table 1
NICE = {"STAT3_PY705": "pSTAT3 Y705", "ECAD": "E-cadherin", "NAKATPASE": "Na/K-ATPase", "PANKERATIN": "Pan-keratin",
        "MINORAXISLENGTH": "Minor axis", "MAJORAXISLENGTH": "Major axis", "CMET": "c-MET", "P4EBP1": "p4EBP1",
        "PGSK3BETA": "pGSK3β", "BETA_CATENIN": "β-catenin", "CYCLIN_B": "Cyclin B", "PHISTONEH3": "pHistone H3",
        "AREA_CELL": "Area", "PERIMETER": "Perimeter", "P21": "p21", "ERK1_2_PT202_PY204": "pERK1/2",
        "EGFR_PY1068": "pEGFR", "AMPHIREGULIN": "Amphiregulin", "BETA_TUBULIN": "β-tubulin", "ECCENTRICITY": "Eccentricity"}


def columns(votes, tiers):
    cohort = list(tiers[tiers.tier <= 3].sort_values(["tier", "coupling"], ascending=[True, False]).index)
    short = votes[(votes.n_up >= 2) | (votes.n_down >= 2)]
    rest = short[~short.feature.isin(cohort)].groupby("feature").size().sort_values(ascending=False)
    return cohort, list(rest.index)


def main():
    votes = pd.read_csv(os.path.join(OUT, "group_shortlist_votes.csv"))
    tiers = pd.read_csv(os.path.join(OUT, "feature_shortlist_tiers.csv"), index_col=0)
    cohort, rest = columns(votes, tiers)
    cols = cohort + rest
    V = votes.set_index(["group", "feature"])

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    y_of = {g: i + (0.6 if i >= N_EPI else 0) for i, g in enumerate(ROWS)}  # gap between compartments
    for g in ROWS:
        y = y_of[g]
        for j, f in enumerate(cols):
            u, d = V.loc[(g, f), "n_up"], V.loc[(g, f), "n_down"]
            if max(u, d) >= 2:
                c = UP if u >= 2 else DOWN
                ax.scatter(j, y, s=150 if max(u, d) == 3 else 85, color=c, zorder=3)
            elif u + d == 1:
                ax.scatter(j, y, s=55, facecolor="white", edgecolor=UP if u else DOWN, linewidth=1.4, zorder=3)
            elif u + d >= 2:  # one up and one down vote
                ax.scatter(j, y, s=55, facecolor="white", edgecolor=MIXED, linewidth=1.4, zorder=3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([NICE.get(f, f) for f in cols], rotation=60, ha="right", fontsize=9)
    for lbl, f in zip(ax.get_xticklabels(), cols):
        if f in cohort and tiers.loc[f, "tier"] == 1:
            lbl.set_fontweight("bold")
    ax.set_yticks([y_of[g] for g in ROWS])
    ax.set_yticklabels([f"Group {g}" for g in ROWS], fontsize=9.5)
    for g in ROWS:  # group color swatch, as Fig. 2
        ax.scatter(-0.95, y_of[g], marker="s", s=70, color=fc.GROUP_COLORS[g], clip_on=False, zorder=4)
    ax.set_xlim(-1.3, len(cols) - 0.5)
    ax.set_ylim(y_of[ROWS[-1]] + 0.7, -1.6)
    ax.axhline((y_of[ROWS[N_EPI - 1]] + y_of[ROWS[N_EPI]]) / 2, color="black", lw=0.8)
    ax.text(len(cols) - 0.5, (y_of[ROWS[0]] + y_of[ROWS[N_EPI - 1]]) / 2, "epithelial", rotation=270, va="center",
            ha="left", fontsize=9, color="#52514e")
    ax.text(len(cols) - 0.5, (y_of[ROWS[N_EPI]] + y_of[ROWS[-1]]) / 2, "non-epithelial", rotation=270, va="center",
            ha="left", fontsize=9, color="#52514e")
    bounds = [0] + list(np.cumsum([sum(tiers.loc[cohort, "tier"] == t) for t in (1, 2, 3)])) + [len(cols)]
    for t, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), start=1):
        if b > a:
            ax.text((a + b - 1) / 2, -1.1, f"tier {t}" if t <= 3 else "group-specific", ha="center", fontsize=9,
                    color="#52514e")
        if a:
            ax.axvline(a - 0.5, color="black", lw=0.8)
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    handles = [Line2D([], [], marker="o", ls="", color=UP, ms=9, label="short-listed, higher"),
               Line2D([], [], marker="o", ls="", color=DOWN, ms=9, label="short-listed, lower"),
               Line2D([], [], marker="o", ls="", color="black", ms=11, label="all three analyses agree"),
               Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=7, label="one analysis only"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=MIXED, ms=7, label="analyses disagree")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5, frameon=False, fontsize=8.5)

    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA5_shortlists.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
