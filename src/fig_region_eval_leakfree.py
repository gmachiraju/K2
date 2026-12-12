"""
Supplementary Figure: Leak-free region-level evaluation (Stage 2 Fixes 1, 2, 5).

Reads outputs/region_eval_leakfree/{size_curve_leakfree,pareto_compactness_and_region_eval,size_filter_curve_leakfree}.csv
(produced by src/region_eval_leakfree.py, job 55587783).
Writes docs/Springer_Nature_LaTeX_Template/figures/figS_region_eval_leakfree.{pdf,png}.

Grayscale, marker-driven palette consistent with the rest of the paper.

Usage:
  python src/fig_region_eval_leakfree.py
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

IN_DIR = os.path.join(fc.OUT, "region_eval_leakfree")
OUT_BASE = os.path.join(fc.FIG_DIR, "figS_region_eval_leakfree")

INK = "#0b0b0b"
DARK = "#3f3e3b"
MID = "#7e7d78"
LIGHT = "#c7c6bf"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(DARK)
    ax.spines["bottom"].set_color(DARK)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=INK, labelsize=8.3)


def main():
    df_sz = pd.read_csv(os.path.join(IN_DIR, "size_curve_leakfree.csv"))
    df_ev = pd.read_csv(os.path.join(IN_DIR, "pareto_compactness_and_region_eval.csv"))
    df_fl = pd.read_csv(os.path.join(IN_DIR, "size_filter_curve_leakfree.csv"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.5,
    })

    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(16.6, 5.1), facecolor="white",
        gridspec_kw={"width_ratios": [1.15, 1.25, 1.10], "wspace": 0.46},
    )

    # ------------------------------------------------------------------
    # Panel A: Fix 5 — Random-region AUROC vs region size (leak-free vs leaky)
    # ------------------------------------------------------------------
    style_ax(axA)
    axA.axhline(0.50, color=LIGHT, lw=1.0, ls=":", zorder=1)

    sz_order = [1, 5, 10, 25, 50, 100, 250, 500, 1000]
    x_full = 2600

    for feat, col, mk, lbl_base in (
        ("emb", INK, "o", "Encoder 512d"),
        ("raw", MID, "s", "Raw markers 34d"),
    ):
        sub = df_sz[(df_sz["feature"] == feat) & (df_sz["pool"] == "max")].copy()
        num = sub[sub["size_num"] > 0].sort_values("size_num")
        full = sub[sub["size"] == "full_graph"].iloc[0]

        xs = list(num["size_num"].to_numpy()) + [x_full]
        lf_m = np.append(num["auroc_leakfree_mean"].to_numpy(), full["auroc_leakfree_mean"])
        lf_s = np.append(num["auroc_leakfree_sd"].to_numpy(), full["auroc_leakfree_sd"])
        lk_m = np.append(num["auroc_leaky_mean"].to_numpy(), full["auroc_leaky_mean"])

        axA.fill_between(xs[:-1], lf_m[:-1] - lf_s[:-1], lf_m[:-1] + lf_s[:-1],
                         color=col, alpha=0.14, zorder=1)
        axA.plot(xs[:-1], lf_m[:-1], color=col, lw=1.9, marker=mk, ms=4.5, zorder=3,
                 label=f"{lbl_base} (leak-free)")
        axA.errorbar([x_full], [lf_m[-1]], yerr=[lf_s[-1]], fmt=mk, color=col, ms=5.5,
                     capsize=2.5, lw=1.2, zorder=4)
        axA.plot(xs[:-1], lk_m[:-1], color=col, lw=1.2, ls="--", marker=mk, ms=4.0,
                 mfc=SURFACE, zorder=2, label=f"{lbl_base} (leaky split)")
        axA.plot([x_full], [lk_m[-1]], marker=mk, color=col, mfc=SURFACE, ms=4.5, zorder=3)

    axA.axvline(1650, color=LIGHT, lw=0.9, ls="--", zorder=1)
    axA.set_xscale("log")
    axA.set_xticks([1, 5, 10, 25, 50, 100, 250, 500, 1000, x_full])
    axA.set_xticklabels(["1", "5", "10", "25", "50", "100", "250", "500", "1k", "Full"], fontsize=7.6)
    axA.set_xlim(0.75, 4200)
    axA.set_ylim(0.36, 1.04)
    axA.set_xlabel("Random connected-region size (cells)")
    axA.set_ylabel("Region-level AUROC (max pooling)")
    axA.set_title("Random-region saturation curve", fontweight="bold", pad=8)

    axA.annotate("1 random cell:\n0.809 leak-free", xy=(1, 0.809), xytext=(2.5, 0.715),
                 fontsize=7.3, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.75))
    axA.annotate("leaky 1k:\n0.995", xy=(1000, 0.995), xytext=(120, 0.990),
                 fontsize=7.3, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    axA.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor=GRID,
               fontsize=6.5, columnspacing=0.8, handlelength=1.6)

    # ------------------------------------------------------------------
    # Panel B: Fixes 1 & 2 — Model 41 (score > 0) leak-free vs controls
    # ------------------------------------------------------------------
    style_ax(axB)
    axB.axvline(0.50, color=LIGHT, lw=1.0, ls=":", zorder=1)

    m41_e = df_ev[(df_ev["name"] == "idx41_K12_r5_sign") & (df_ev["feature"] == "emb")].iloc[0]
    m41_r = df_ev[(df_ev["name"] == "idx41_K12_r5_sign") & (df_ev["feature"] == "raw")].iloc[0]
    cp_e = df_ev[(df_ev["name"] == "cellprob_gt0.5") & (df_ev["feature"] == "emb")].iloc[0]
    cp_r = df_ev[(df_ev["name"] == "cellprob_gt0.5") & (df_ev["feature"] == "raw")].iloc[0]
    fg_e = df_sz[(df_sz["feature"] == "emb") & (df_sz["pool"] == "max") & (df_sz["size"] == "full_graph")].iloc[0]
    fg_r = df_sz[(df_sz["feature"] == "raw") & (df_sz["pool"] == "max") & (df_sz["size"] == "full_graph")].iloc[0]

    rows_b = [
        ("Asym. prospector\n(C1 sal vs C0 rand)", m41_e.asym_prosp_mean, m41_e.asym_prosp_sd,
         m41_r.asym_prosp_mean, m41_r.asym_prosp_sd, m41_e.asym_leaky_mean, m41_r.asym_leaky_mean),
        ("Size-matched random\n(C1 rand vs C0 rand)", m41_e.matched_rand_mean, m41_e.matched_rand_sd,
         m41_r.matched_rand_mean, m41_r.matched_rand_sd, np.nan, np.nan),
        ("Sym. prospector\n(C1 sal vs C0 sal)", m41_e.sym_prosp_mean, m41_e.sym_prosp_sd,
         m41_r.sym_prosp_mean, m41_r.sym_prosp_sd, np.nan, np.nan),
        ("Pooled salient\n(symmetric)", m41_e.sym_pooled_mean, m41_e.sym_pooled_sd,
         m41_r.sym_pooled_mean, m41_r.sym_pooled_sd, np.nan, np.nan),
        ("Cell-prob > 0.5\n(symmetric)", cp_e.sym_prosp_mean, cp_e.sym_prosp_sd,
         cp_r.sym_prosp_mean, cp_r.sym_prosp_sd, np.nan, np.nan),
        ("Full-graph\nmax pool", fg_e.auroc_leakfree_mean, fg_e.auroc_leakfree_sd,
         fg_r.auroc_leakfree_mean, fg_r.auroc_leakfree_sd, np.nan, np.nan),
        ("Within-C1 probe\nwin-rate", m41_e.within_c1_probe_win_mean, m41_e.within_c1_probe_win_sd,
         m41_r.within_c1_probe_win_mean, m41_r.within_c1_probe_win_sd, np.nan, np.nan),
    ]

    ys = np.arange(len(rows_b))
    for i, (lbl, em, es, rm, rs, elk, rlk) in enumerate(rows_b):
        axB.errorbar([em], [i - 0.14], xerr=[es], fmt="o", color=INK, mfc=INK, ms=5.5,
                     capsize=2.5, lw=1.2, zorder=4, label="Encoder 512d (leak-free)" if i == 0 else None)
        axB.errorbar([rm], [i + 0.14], xerr=[rs], fmt="s", color=DARK, mfc=SURFACE, ms=5.5,
                     capsize=2.5, lw=1.2, zorder=4, label="Raw markers 34d (leak-free)" if i == 0 else None)
        if np.isfinite(elk):
            axB.scatter([elk], [i - 0.14], marker="x", s=34, c=MID, lw=1.1, zorder=5,
                        label="Original leaky split" if i == 0 else None)
            axB.scatter([rlk], [i + 0.14], marker="x", s=34, c=MID, lw=1.1, zorder=5)

    axB.axhline(5.5, color=MID, lw=0.8, ls="--", zorder=1)
    axB.set_yticks(ys)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=7.6)
    axB.invert_yaxis()
    axB.set_xlim(0.44, 1.03)
    axB.set_xlabel("Held-out AUROC / paired win-rate (± s.d.)")
    axB.set_title("Model 41 (score > 0): leak-free controls", fontweight="bold", pad=8)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.9)

    # ------------------------------------------------------------------
    # Panel C: Leak-free size-filtration curve (Supp Fig 5C counterpart)
    # ------------------------------------------------------------------
    style_ax(axC)
    axC.axhline(0.50, color=LIGHT, lw=1.0, ls=":", zorder=1)

    cut_order = [">0", ">1", ">10", ">25", "pooled"]
    cut_labels = [">0", ">1", ">10", ">25", "Pooled"]
    xc = np.arange(len(cut_order))

    for feat, col, prefix in (("emb", INK, "Enc"), ("raw", MID, "Raw")):
        sub = df_fl[(df_fl["name"] == "idx41_K12_r5_sign") & (df_fl["feature"] == feat)].set_index("cutoff").loc[cut_order]
        axC.plot(xc, sub["asym_mean"], color=col, lw=1.8, ls="-", marker="o", ms=4.5, zorder=4,
                 label=f"{prefix}: asym. (C1 sal vs C0 rand)")
        axC.plot(xc[:-1], sub["rand_mean"].iloc[:-1], color=col, lw=1.3, ls="--", marker="D", ms=4.0,
                 mfc=SURFACE, zorder=3, label=f"{prefix}: size-matched random")
        axC.plot(xc, sub["sym_mean"], color=col, lw=1.4, ls=":", marker="^", ms=4.5,
                 mfc=SURFACE, zorder=3, label=f"{prefix}: sym. (C1 sal vs C0 sal)")

    axC.set_xticks(xc)
    axC.set_xticklabels(cut_labels, fontsize=8.0)
    axC.set_xlim(-0.3, 4.3)
    axC.set_ylim(0.36, 1.04)
    axC.set_xlabel("Connected-component size filter (cells)")
    axC.set_ylabel("Leak-free AUROC (sample-grouped CV)")
    axC.set_title("Model 41 (score > 0): size filtration", fontweight="bold", pad=8)
    axC.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor=GRID,
               fontsize=6.2, columnspacing=0.7, handlelength=1.6)

    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C")):
        ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK)

    for ext in ("pdf", "png"):
        out = f"{OUT_BASE}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
