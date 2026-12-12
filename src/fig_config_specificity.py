"""
Supplementary Figure: Held-out class specificity, K=12->13 phase transition, and precision-parsimony
Pareto frontier across all 520 grid-search prospector configurations.

Reads outputs/config_specificity_all.csv (produced by config_specificity_scan.py).
Writes docs/Springer_Nature_LaTeX_Template/figures/figS_config_specificity.{pdf,png}.

Grayscale, marker-driven palette consistent with the rest of the paper (group colors reserved for cell groups).

Usage:
  python src/fig_config_specificity.py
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

CSV = os.path.join(fc.OUT, "config_specificity_all.csv")
OUT_BASE = os.path.join(fc.FIG_DIR, "figS_config_specificity")

INK = "#0b0b0b"
DARK = "#3f3e3b"
MID = "#7e7d78"
LIGHT = "#c7c6bf"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"

SETTING_META = {
    "a1e+10t1": (r"$\alpha=10^{10},\,\tau=1$ (paper setting)", "o", INK, INK, 34),
    "a1e+10t0": (r"$\alpha=10^{10},\,\tau=0$", "^", DARK, SURFACE, 30),
    "pred": ("Elastic-net predictive", "s", MID, SURFACE, 24),
    "a0.05t1": (r"$\alpha=0.05,\,\tau=1$", "x", MID, MID, 24),
    "a0.05t0": (r"$\alpha=0.05,\,\tau=0$", "+", MID, MID, 26),
}


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(DARK)
    ax.spines["bottom"].set_color(DARK)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=INK, labelsize=8.5)


def pareto_2d_max_min(df, max_col, min_col):
    """Non-dominated points maximizing max_col and minimizing min_col."""
    sub = df.dropna(subset=[max_col, min_col]).sort_values([min_col, max_col], ascending=[True, False])
    front = []
    best_y = -np.inf
    for row in sub.itertuples():
        y = getattr(row, max_col)
        if y > best_y:
            front.append(row)
            best_y = y
    return pd.DataFrame(front)


def main():
    df = pd.read_csv(CSV)
    sign = df[(df["kernel"] == "heldout") & (df["rule"] == "sign")].copy()
    otsu = df[(df["kernel"] == "heldout") & (df["rule"] == "otsu-sample")].copy()
    base = float(sign["base_c1_share"].iloc[0])

    s_main = sign[sign["setting"] == "a1e+10t1"].copy()
    o_main = otsu[otsu["setting"] == "a1e+10t1"].copy()

    def get_row(frame, idx):
        return frame[frame["idx"] == idx].iloc[0]

    r41 = get_row(sign, 41)
    r41_o = get_row(otsu, 41)
    r378 = get_row(sign, 378)
    r466 = get_row(sign, 466)
    r107 = get_row(sign, 107)
    r160 = get_row(sign, 160)
    r221 = get_row(sign, 221)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), facecolor="white")
    fig.subplots_adjust(hspace=0.32, wspace=0.28)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # Panel A: Held-out precision lift vs K (phase transition at K=12->13)
    # ------------------------------------------------------------------
    style_ax(axA)
    axA.axhline(0, color=MID, lw=0.9, ls="--", zorder=1)
    axA.axvline(12.5, color=DARK, lw=1.0, ls=":", zorder=1)

    # All (K, r) points for a1e10t1
    axA.scatter(s_main["K"], s_main["lift"], s=20, c=LIGHT, edgecolors=MID, lw=0.6, zorder=2,
                label=r"Individual $r \in \{1..8\}$ ($\mathrm{score}>0$)")
    g_s = s_main.groupby("K")["lift"].agg(["mean", "min", "max"])
    axA.fill_between(g_s.index, g_s["min"], g_s["max"], color=LIGHT, alpha=0.35, zorder=1)
    axA.plot(g_s.index, g_s["mean"], color=INK, lw=2.0, marker="o", ms=4.5, zorder=3,
             label=r"Mean across $r$ ($\mathrm{score}>0$)")

    # Otsu reference curve
    g_o = o_main.groupby("K")["lift"].agg(["mean", "min", "max"])
    axA.fill_between(g_o.index, g_o["min"], g_o["max"], color=GRID, alpha=0.55, zorder=1)
    axA.plot(g_o.index, g_o["mean"], color=MID, lw=1.5, ls="--", marker="v", ms=4, mfc=SURFACE, zorder=3,
             label="Mean across $r$ (per-sample Otsu)")

    # Highlight key models
    axA.scatter([r41.K], [r41.lift], s=110, marker="*", c=INK, edgecolors="white", lw=0.6, zorder=6)
    axA.annotate("41 (K12, r5)\n+0.119", xy=(r41.K, r41.lift), xytext=(9.0, 0.148),
                 fontsize=7.8, fontweight="bold", color=INK,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.8),
                 bbox=dict(fc="white", ec=INK, lw=0.7, pad=1.8))
    axA.scatter([r378.K, r466.K, r160.K], [r378.lift, r466.lift, r160.lift],
                s=38, marker="D", c=SURFACE, edgecolors=INK, lw=1.1, zorder=5)
    axA.annotate("378 (K13, r3)", xy=(r378.K, r378.lift), xytext=(14.2, 0.095),
                 fontsize=7.5, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axA.annotate("466 (K13, r1)", xy=(r466.K, r466.lift), xytext=(13.5, 0.232),
                 fontsize=7.5, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axA.annotate("160 (K19, r1)", xy=(r160.K, r160.lift), xytext=(15.8, 0.248),
                 fontsize=7.5, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axA.text(12.70, 0.018, "K=12 → 13\njump", fontsize=7.6, color=DARK, style="italic", va="bottom")

    axA.set_xticks(range(8, 21))
    axA.set_xlim(7.5, 20.5)
    axA.set_ylim(-0.085, 0.28)
    axA.set_xlabel("Codebook size $K$ (number of cell groups)")
    axA.set_ylabel(f"Held-out precision lift (vs. base {base:.3f})")
    axA.set_title(r"Held-out precision lift across $K$ ($\alpha=10^{10},\,\tau=1$)", fontweight="bold", pad=8)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID)

    # ------------------------------------------------------------------
    # Panel B: Sample-level flagged-fraction AUROC vs K
    # ------------------------------------------------------------------
    style_ax(axB)
    axB.axhline(0.50, color=MID, lw=0.9, ls="--", zorder=1)
    axB.axvline(12.5, color=DARK, lw=1.0, ls=":", zorder=1)

    axB.scatter(s_main["K"], s_main["frac_auroc"], s=20, c=LIGHT, edgecolors=MID, lw=0.6, zorder=2,
                label=r"Individual $r \in \{1..8\}$ ($\mathrm{score}>0$)")
    gf_s = s_main.groupby("K")["frac_auroc"].agg(["mean", "min", "max"])
    axB.fill_between(gf_s.index, gf_s["min"], gf_s["max"], color=LIGHT, alpha=0.35, zorder=1)
    axB.plot(gf_s.index, gf_s["mean"], color=INK, lw=2.0, marker="o", ms=4.5, zorder=3,
             label=r"Mean across $r$ ($\mathrm{score}>0$)")

    gf_o = o_main.groupby("K")["frac_auroc"].agg(["mean", "min", "max"])
    axB.fill_between(gf_o.index, gf_o["min"], gf_o["max"], color=GRID, alpha=0.55, zorder=1)
    axB.plot(gf_o.index, gf_o["mean"], color=MID, lw=1.5, ls="--", marker="v", ms=4, mfc=SURFACE, zorder=3,
             label="Mean across $r$ (per-sample Otsu)")

    axB.scatter([r41.K], [r41.frac_auroc], s=110, marker="*", c=INK, edgecolors="white", lw=0.6, zorder=6)
    axB.annotate("41 (K12, r5)\n0.626", xy=(r41.K, r41.frac_auroc), xytext=(8.5, 0.658),
                 fontsize=7.8, fontweight="bold", color=INK,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.8),
                 bbox=dict(fc="white", ec=INK, lw=0.7, pad=1.8))
    axB.scatter([r378.K, r221.K], [r378.frac_auroc, r221.frac_auroc],
                s=38, marker="D", c=SURFACE, edgecolors=INK, lw=1.1, zorder=5)
    axB.annotate("378 (K13, r3)\n0.658", xy=(r378.K, r378.frac_auroc), xytext=(14.4, 0.580),
                 fontsize=7.5, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axB.annotate("221 (K19, r4)\n0.715", xy=(r221.K, r221.frac_auroc), xytext=(15.1, 0.728),
                 fontsize=7.5, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axB.text(12.70, 0.515, "K=12 → 13\n+0.061 mean", fontsize=7.6, color=DARK, style="italic", va="bottom")

    axB.set_xticks(range(8, 21))
    axB.set_xlim(7.5, 20.5)
    axB.set_ylim(0.41, 0.768)
    axB.set_xlabel("Codebook size $K$ (number of cell groups)")
    axB.set_ylabel("Sample-level flagged-fraction AUROC")
    axB.set_title(r"Patient-class AUROC from flagged fraction alone", fontweight="bold", pad=8)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID)

    # ------------------------------------------------------------------
    # Panel C: Precision-parsimony Pareto frontier (n_nonzero vs lift)
    # ------------------------------------------------------------------
    style_ax(axC)
    axC.axhline(0, color=MID, lw=0.8, ls="--", zorder=1)

    valid_c = sign[(sign["c1_rate"] >= 0.10) & sign["lift"].notna()].copy()
    for setting in ("pred", "a1e+10t0", "a0.05t0", "a0.05t1", "a1e+10t1"):
        sub = valid_c[valid_c["setting"] == setting]
        if sub.empty:
            continue
        lbl, mk, ec, fc_col, sz = SETTING_META[setting]
        alpha_v = 0.85 if setting == "a1e+10t1" else 0.50
        if mk in ("x", "+"):
            axC.scatter(sub["n_nonzero"], sub["lift"], s=sz, marker=mk, c=ec, lw=0.9, alpha=0.65,
                        zorder=2, label=lbl)
        else:
            axC.scatter(sub["n_nonzero"], sub["lift"], s=sz, marker=mk, facecolors=fc_col,
                        edgecolors=ec, lw=0.75, alpha=alpha_v, zorder=3 if setting == "a1e+10t1" else 2,
                        label=lbl)

    sensible = sign[(sign["setting"] == "a1e+10t1") & (sign["c1_rate"] >= 0.10) & (sign["c1_rate"] <= 0.35)]
    pf = pareto_2d_max_min(sensible, "lift", "n_nonzero")
    axC.step(pf["n_nonzero"], pf["lift"], where="post", color=INK, lw=1.6, ls="-", zorder=4,
             label=r"Pareto frontier ($0.10 \leq c_1 \leq 0.35$)")

    axC.scatter([r41.n_nonzero], [r41.lift], s=125, marker="*", c=INK, edgecolors="white", lw=0.6, zorder=6)
    axC.annotate("41 (K12, r5; 23 terms)\nselected, lift +0.119", xy=(r41.n_nonzero, r41.lift),
                 xytext=(126, 0.045), fontsize=7.5, fontweight="bold", color=INK,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.8, connectionstyle="arc3,rad=0.18"),
                 bbox=dict(fc="white", ec=INK, lw=0.7, pad=1.8))

    for row_pt, txt, xyoff in [
        (r466, "466 (K13, r1; 34 terms)", (12, 0.236)),
        (r378, "378 (K13, r3; 34 terms)", (56, 0.092)),
        (r160, "160 (K19, r1; 98 terms)", (34, 0.260)),
    ]:
        axC.scatter([row_pt.n_nonzero], [row_pt.lift], s=42, marker="D", c=SURFACE, edgecolors=INK, lw=1.1, zorder=5)
        axC.annotate(txt, xy=(row_pt.n_nonzero, row_pt.lift), xytext=xyoff,
                     fontsize=7.3, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))

    axC.set_xlim(-5, 232)
    axC.set_ylim(-0.02, 0.282)
    axC.set_xlabel("Non-zero kernel terms (parsimony: fewer = simpler)")
    axC.set_ylabel("Held-out precision lift")
    axC.set_title(r"Precision–parsimony Pareto frontier ($c_1 \geq 0.10$, $\mathrm{score}>0$)", fontweight="bold", pad=8)
    axC.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.0)

    axC_r = axC.twinx()
    axC_r.spines["top"].set_visible(False)
    axC_r.spines["left"].set_visible(False)
    axC_r.spines["right"].set_color(MID)
    y0, y1 = axC.get_ylim()
    axC_r.set_ylim(y0 + base, y1 + base)
    axC_r.set_ylabel("Held-out precision", color=DARK, fontsize=8.8)
    axC_r.tick_params(colors=DARK, labelsize=8.0)

    # ------------------------------------------------------------------
    # Panel D: c0_rate vs c1_rate (score > 0 vs per-sample Otsu across all 520 models)
    # ------------------------------------------------------------------
    style_ax(axD)
    axD.plot([0, 0.72], [0, 0.72], color=MID, lw=1.1, ls="--", zorder=1, label="No class specificity ($c_1 = c_0$)")
    axD.plot([0, 0.36], [0, 0.72], color=LIGHT, lw=0.9, ls=":", zorder=1)
    axD.text(0.32, 0.67, "2×", fontsize=7.5, color=MID, ha="right")

    axD.scatter(otsu["c0_rate"], otsu["c1_rate"], s=16, marker="v", facecolors=SURFACE,
                edgecolors=MID, lw=0.6, alpha=0.65, zorder=2, label="Per-sample Otsu (all 520 models)")

    s_other = sign[sign["setting"] != "a1e+10t1"]
    axD.scatter(s_other["c0_rate"], s_other["c1_rate"], s=16, marker="o", facecolors=LIGHT,
                edgecolors=MID, lw=0.5, alpha=0.65, zorder=2, label=r"$\mathrm{score}>0$ (other kernel settings)")
    axD.scatter(s_main["c0_rate"], s_main["c1_rate"], s=26, marker="o", facecolors=INK,
                edgecolors="white", lw=0.35, alpha=0.85, zorder=3, label=r"$\mathrm{score}>0$ ($\alpha=10^{10},\,\tau=1$)")

    axD.scatter([r41_o.c0_rate], [r41_o.c1_rate], s=60, marker="v", c=SURFACE, edgecolors=INK, lw=1.3, zorder=5)
    axD.scatter([r41.c0_rate], [r41.c1_rate], s=125, marker="*", c=INK, edgecolors="white", lw=0.6, zorder=6)
    axD.annotate("", xy=(r41.c0_rate + 0.01, r41.c1_rate + 0.004), xytext=(r41_o.c0_rate - 0.01, r41_o.c1_rate - 0.004),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1.2, ls="-", connectionstyle="arc3,rad=0.18"), zorder=5)
    axD.annotate("41 (Otsu)\nc0=0.38, c1=0.33", xy=(r41_o.c0_rate, r41_o.c1_rate), xytext=(0.45, 0.21),
                 fontsize=7.5, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axD.annotate("41 (score > 0)\nc0=0.15, c1=0.24", xy=(r41.c0_rate, r41.c1_rate), xytext=(0.015, 0.56),
                 fontsize=7.5, fontweight="bold", color=INK,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=0.8),
                 bbox=dict(fc="white", ec=INK, lw=0.7, pad=1.8))

    for row_pt, txt, xyoff in [
        (r378, "378 (K13, r3)", (0.015, 0.45)),
        (r160, "160 (K19, r1)", (0.010, 0.35)),
        (r466, "466 (K13, r1)", (0.14, 0.08)),
    ]:
        axD.scatter([row_pt.c0_rate], [row_pt.c1_rate], s=40, marker="D", c=SURFACE, edgecolors=INK, lw=1.1, zorder=5)
        axD.annotate(txt, xy=(row_pt.c0_rate, row_pt.c1_rate), xytext=xyoff,
                     fontsize=7.3, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))

    axD.set_xlim(-0.01, 0.70)
    axD.set_ylim(-0.01, 0.72)
    axD.set_xlabel("Class-0 held-out flagged cell rate ($c_0$)")
    axD.set_ylabel("Class-1 held-out flagged cell rate ($c_1$)")
    axD.set_title(r"Held-out firing specificity: $\mathrm{score}>0$ vs. per-sample Otsu", fontweight="bold", pad=8)
    axD.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID)

    # Panel letters
    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C"), (axD, "D")):
        ax.text(-0.13, 1.07, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK)

    for ext in ("pdf", "png"):
        out = f"{OUT_BASE}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
