"""
Supplementary figure: Filtration operating curve and unseen-biopsy distillation
across symmetric score-threshold / positive-gated Otsu rules and local spatial context
for the selected prospector configuration (model 41: K=12, r=5, 23 terms).

Reads:
  notebooks/spatial-bio/outputs/optionA_sign/gated_threshold_sweep_{part1,part2}.csv

Writes:
  docs/Springer_Nature_LaTeX_Template/figures/figS_distill_filtration.{pdf,png}
"""
import os
import sys

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_common as fc
import run_verifier_suite as rvs

OPT_DIR = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "optionA_sign")
FIG_DIR = "/oak/stanford/groups/paragm/gautam/prospection/K2/docs/Springer_Nature_LaTeX_Template/figures"

INK = "#0b0b0b"
DARK = "#3f3e3b"
MID = "#7e7d78"
LIGHT = "#c7c6bf"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"


def main():
    p1 = pd.read_csv(os.path.join(OPT_DIR, "gated_threshold_sweep_part1.csv")).set_index("rule")
    p2 = pd.read_csv(os.path.join(OPT_DIR, "gated_threshold_sweep_part2.csv")).set_index("rule")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.2, 4.5), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor("white")
    for ax in (axA, axB):
        ax.set_facecolor(SURFACE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(DARK)
        ax.spines["bottom"].set_color(DARK)
        ax.grid(True, color=GRID, linewidth=0.7, linestyle="-", zorder=0)
        ax.set_axisbelow(True)

    # ---------------- Panel A: Precision vs MRD (5-fold held-out) ----------------
    # Selection compactness window MRD <= 4
    axA.axvspan(0.4, 4.0, color="#efeee9", alpha=0.75, zorder=0)
    axA.axvline(4.0, color=MID, linestyle=":", linewidth=0.9, zorder=1)
    axA.text(3.85, 0.495, "MRD <= 4\nwindow", ha="right", va="center", fontsize=7.5, color=MID)

    # Reference horizontal lines
    axA.axhline(0.446, color=MID, linestyle=":", linewidth=1.0, zorder=1)
    axA.text(12.2, 0.449, "Cohort base (0.446)", ha="right", va="bottom", fontsize=7.5, color=MID)
    axA.axhline(0.676, color=DARK, linestyle="--", linewidth=1.0, zorder=1)
    axA.text(12.2, 0.679, "K=19 ceiling (idx 160, 98 terms: 0.676)", ha="right", va="bottom", fontsize=7.5, color=DARK)

    # Fixed threshold sweep curve
    fixed_rules = ["score>0", "score>10", "score>20", "score>40", "score>60"]
    fx = [p1.loc[r, "MRD"] for r in fixed_rules]
    fy = [p1.loc[r, "prec"] for r in fixed_rules]
    axA.plot(fx, fy, color=DARK, linewidth=1.6, zorder=3, label="Fixed threshold (score > t)")
    axA.scatter(fx, fy, s=42, facecolor="white", edgecolor=INK, linewidth=1.3, zorder=4)

    # Labels for fixed thresholds (carefully offset, zero line crossings)
    fixed_offsets = {
        "score>0": (-4, -14, "right"),
        "score>10": (6, 6, "left"),
        "score>20": (6, 6, "left"),
        "score>40": (6, -10, "left"),
        "score>60": (7, 9, "left"),
    }
    for r in fixed_rules:
        dx, dy, ha = fixed_offsets[r]
        lbl = f"{r}\n(100%)" if r == "score>0" else r
        axA.annotate(
            lbl,
            (p1.loc[r, "MRD"], p1.loc[r, "prec"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color=DARK, ha=ha, va="center",
        )

    # Parameter-free Otsu-gated rules
    otsu_specs = [
        ("sign&otsu-sample", "^", 62, MID, "sign & otsu-sample\n(100% C1)", (8, -11), "left", None),
        ("pos-otsu-sample", "D", 62, DARK, "pos-otsu-sample\n(100% C1, MRD 2.62)", (8, -14), "left", None),
        ("pos-otsu-global", "*", 155, INK, "pos-otsu-global (t=54.5)\n0.683, MRD 1.35 (79% C1)", (44, 15), "left",
         dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=2, shrinkB=5)),
    ]
    for r, mk, sz, col, txt, (dx, dy), ha, arr in otsu_specs:
        axA.scatter(
            [p1.loc[r, "MRD"]], [p1.loc[r, "prec"]],
            marker=mk, s=sz, facecolor=col, edgecolor=INK, linewidth=0.9, zorder=5,
            label=r,
        )
        axA.annotate(
            txt,
            (p1.loc[r, "MRD"], p1.loc[r, "prec"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, fontweight="bold" if r == "pos-otsu-global" else "normal",
            color=INK if r != "sign&otsu-sample" else DARK, ha=ha, va="center",
            arrowprops=arr,
        )

    # Ungated per-sample Otsu reference (from config_specificity_all + region_eval_leakfree)
    axA.scatter([2.10], [0.411], marker="x", s=55, color=MID, linewidth=1.6, zorder=4, label="Ungated per-sample Otsu")
    axA.annotate(
        "Ungated Otsu\n(0.411, lift -0.035)",
        (2.10, 0.411), xytext=(8, 2), textcoords="offset points",
        fontsize=7.4, color=MID, ha="left", va="center",
    )

    axA.set_xlim(0.4, 12.6)
    axA.set_ylim(0.395, 0.742)
    axA.set_xlabel("Median class-1 region dispersion (MRD; lower = more compact)", fontsize=8.8)
    axA.set_ylabel("Held-out class-1 precision (5-fold CV)", fontsize=8.8)
    axA.set_title("A  Filtration specificity vs. compactness (model 41, 23 terms)", loc="left", fontsize=9.5, fontweight="bold", pad=8)

    # ---------------- Panel B: Unseen-biopsy distillation AUROC ----------------
    order = [
        ("score>0", "score>0\n(20%)"),
        ("score>10", "score>10\n(15%)"),
        ("sign&otsu-sample", "sign&otsu\n(14%)"),
        ("score>20", "score>20\n(13%)"),
        ("pos-otsu-sample", "pos-otsu\n(samp, 9%)"),
        ("score>40", "score>40\n(9%)"),
        ("pos-otsu-global", "pos-otsu\n(glob, 9%)"),
        ("score>60", "score>60\n(6%)"),
    ]
    xs = np.arange(len(order))
    rkeys = [k for k, _ in order]
    xlabels = [lbl for _, lbl in order]

    mlp_c = [p2.loc[k, "cell34_MLP"] for k in rkeys]
    mlp_1 = [p2.loc[k, "hop1_MLP"] for k in rkeys]
    mlp_5 = [p2.loc[k, "hop5_MLP"] for k in rkeys]
    blr_c = [p2.loc[k, "cell34_BLR"] for k in rkeys]
    blr_5 = [p2.loc[k, "hop5_BLR"] for k in rkeys]

    # Subtle shaded band highlighting the local-context gain (cell34d -> +5hop68d for MLP)
    axB.fill_between(xs, mlp_c, mlp_5, color=LIGHT, alpha=0.35, zorder=1)

    axB.plot(xs, mlp_5, color=INK, linewidth=1.8, marker="o", markersize=6.0, markerfacecolor=INK, markeredgecolor=INK, zorder=5, label="MLP: cell + 5-hop mean (68d)")
    axB.plot(xs, mlp_1, color=DARK, linewidth=1.3, linestyle="--", marker="s", markersize=5.0, markerfacecolor=DARK, markeredgecolor=INK, zorder=4, label="MLP: cell + 1-hop mean (68d)")
    axB.plot(xs, mlp_c, color=INK, linewidth=1.5, marker="o", markersize=5.8, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.2, zorder=4, label="MLP: single-cell markers (34d)")
    axB.plot(xs, blr_5, color=MID, linewidth=1.2, linestyle="-.", marker="^", markersize=5.0, markerfacecolor=MID, markeredgecolor=DARK, zorder=3, label="BLR: cell + 5-hop mean (68d)")
    axB.plot(xs, blr_c, color=MID, linewidth=1.1, linestyle=":", marker="^", markersize=5.0, markerfacecolor="white", markeredgecolor=MID, markeredgewidth=1.1, zorder=3, label="BLR: single-cell markers (34d)")

    # Highlight key values at score>0, pos-otsu-sample, pos-otsu-global, score>60
    ann_pts = [
        (0, mlp_c[0], f"{mlp_c[0]:.3f}", (4, -12), "left", DARK),
        (0, mlp_1[0], f"{mlp_1[0]:.3f}", (0, 10), "center", INK),
        (4, mlp_c[4], f"{mlp_c[4]:.3f}", (0, -13), "center", DARK),
        (4, mlp_5[4], f"{mlp_5[4]:.3f}", (0, 8), "center", INK),
        (6, mlp_c[6], f"{mlp_c[6]:.3f}", (0, -13), "center", DARK),
        (6, mlp_5[6], f"{mlp_5[6]:.3f}", (0, 8), "center", INK),
        (7, mlp_5[7], f"{mlp_5[7]:.3f}", (-2, 8), "right", INK),
    ]
    for xi, yi, txt, (dx, dy), ha, col in ann_pts:
        axB.annotate(
            txt, (xi, yi), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if xi in (4, 6) else "normal",
            color=col, ha=ha, va="center",
        )

    # Vertical faint highlight behind pos-otsu-sample and pos-otsu-global
    for hi in (4, 6):
        axB.axvspan(hi - 0.32, hi + 0.32, color="#e8e7e1", alpha=0.55, zorder=0)

    axB.set_xticks(xs)
    axB.set_xticklabels(xlabels, fontsize=7.4)
    axB.set_ylim(0.60, 0.975)
    axB.set_xlim(-0.45, len(order) - 0.45)
    axB.set_xlabel("Symmetric filtration rule (% positive in 51 held-out test biopsies)", fontsize=8.8)
    axB.set_ylabel("Unseen-biopsy distillation AUROC", fontsize=8.8)
    axB.set_title("B  Unseen-biopsy distillation across filtration & spatial context", loc="left", fontsize=9.5, fontweight="bold", pad=8)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.3, handlelength=2.1)

    plt.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        out_path = os.path.join(FIG_DIR, f"figS_distill_filtration.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print("Wrote", out_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
