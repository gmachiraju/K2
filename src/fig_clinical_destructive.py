"""
Clinical AJCC-stage validation and destructive Group-10-border signature figure.

Panels:
  A  Multivariable Cox proportional hazards forest plot (n=253 AJCC-staged patients, 94 deaths;
     each spatial metric adjusted for AJCC stage, histology, age, and sex): protective score > 0
     fraction (HR 0.68, p=0.0017), destructive Group 10 fraction (HR 1.25, p=0.016), combined
     score < 0 (HR 1.12, p=0.32), patient-specific Group 8 (74% of score < 0; HR 0.75, p=0.29),
     and AJCC stage benchmark (HR 1.85, p=2.7e-6).
  B  Within-AJCC-stage five-year survival AUROC of out-of-fold score > 0 fraction (Stage I, II,
     III-IV) alongside 5-fold CV AUROC of clinical covariates alone vs. clinical + flagged fraction.
  C  Conserved destructive border signature of Group-10-adjacent cells (n10 > 0, n8 == 0) inside
     Groups 11, 5, and 0 (held-out AUROC 0.854, 0.837, 0.809 on 51 unseen biopsies): diverging
     log2 fold-change dot-matrix across key proliferation/mTORC1/MAPK and differentiation/brake markers.

Writes docs/Springer_Nature_LaTeX_Template/figures/fig_clinical_destructive.{pdf,png}.

Usage:
  python src/fig_clinical_destructive.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

import fig_common as fc

OPT = os.path.join(fc.OUT, "optionA_sign")
CLINICAL_CSV = os.path.join(fc.HAZY_DATA, "GE_Lung", "full_clinical.csv")
META_PKL = os.path.join(OPT, "cell_salience_table.pkl")
VAL_CSV = os.path.join(OPT, "clinical_stage_validation.csv")
BORDER_CSV = os.path.join(OPT, "group10_border_summary.csv")

INK, DARK, MUTED, LIGHT, GRID, SURFACE = "#111111", "#333333", "#666666", "#b8b8b4", "#e6e6e2", "#fcfcfb"
RED, BLUE = "#C8312B", "#2D6DB5"

NICE = {
    "PHISTONEH3": "pHistone H3",
    "P4EBP1": "p4EBP1",
    "ERK": "ERK",
    "P21": "p21",
    "CK7": "CK7",
    "BETA_TUBULIN": "β-tubulin",
    "EGFR": "EGFR",
    "ECAD": "E-cadherin",
    "AMPHIREGULIN": "Amphiregulin",
    "VGFR2": "VGFR2",
    "IGF1R": "IGF1R",
    "PANKERATIN": "Pan-keratin",
    "STAT3": "STAT3",
}


def compute_cox_rows():
    lbl = pd.read_csv(CLINICAL_CSV)
    meta = pd.read_pickle(META_PKL)
    samp = meta.groupby("sample_id").agg(
        label=("label", "first"),
        frac_pos=("sign_ho", "mean"),
        frac_neg=("score_ho", lambda s: (s < 0).mean()),
        g10=("group", lambda s: (s == 10).mean()),
        g8=("group", lambda s: (s == 8).mean()),
    ).reset_index().merge(lbl, left_on="sample_id", right_on="Unique.ID.", how="left")
    samp["stage_ord"] = samp["AJCC.2007.Stage"].map(
        {"IA": 1, "IB": 1, "IIA": 2, "IIB": 2, "IIIA": 3, "IIIB": 3, "IV": 4}
    )
    dfm = samp.dropna(subset=["stage_ord", "Age", "sex", "pathology"]).copy()
    dfm["is_A"] = (dfm["pathology"] == "A").astype(float)
    dfm["is_S"] = (dfm["pathology"] == "S").astype(float)
    dfm["age_z"] = (dfm["Age"] - dfm["Age"].mean()) / dfm["Age"].std()

    rows = []
    specs = [
        ("Protective score > 0\n(per s.d.)", "frac_pos", BLUE, True),
        ("Destructive Group 10\n(per s.d.)", "g10", RED, True),
        ("All score < 0 combined\n(per s.d.)", "frac_neg", MUTED, False),
        ("Group 8 (74% of score < 0)\n(per s.d.)", "g8", MUTED, False),
    ]
    stage_row = None
    for label, col, color, sig_color in specs:
        z = (dfm[col] - dfm[col].mean()) / dfm[col].std()
        X = pd.concat([z.rename("z"), dfm[["stage_ord", "is_A", "is_S", "age_z", "sex"]]], axis=1)
        fit = PHReg(dfm["survival"], X, status=dfm["event"]).fit()
        ci = fit.conf_int()
        rows.append(dict(
            label=label, hr=float(np.exp(fit.params[0])),
            lo=float(np.exp(ci[0, 0])), hi=float(np.exp(ci[0, 1])),
            p=float(fit.pvalues[0]), color=color, bold=sig_color,
        ))
        if col == "frac_pos":
            stage_row = dict(
                label="AJCC Stage\n(per stage, benchmark)", hr=float(np.exp(fit.params[1])),
                lo=float(np.exp(ci[1, 0])), hi=float(np.exp(ci[1, 1])),
                p=float(fit.pvalues[1]), color=INK, bold=True,
            )
    rows.append(stage_row)
    return rows


def main():
    cox_rows = compute_cox_rows()
    val = pd.read_csv(VAL_CSV).set_index("analysis")
    bdf = pd.read_csv(BORDER_CSV)

    fig = plt.figure(figsize=(15.8, 5.0), facecolor="white")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.30, 1.15, 1.38, 0.07], wspace=0.46)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[0, 3])
    for ax in (axA, axB, axC):
        ax.set_facecolor(SURFACE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(DARK)
        ax.spines["bottom"].set_color(DARK)

    # ---------------- Panel A: Stage-adjusted Multivariable Cox Forest Plot ----------------
    ys = np.array([4.3, 3.3, 2.3, 1.3, 0.0])
    axA.axvline(1.0, color=DARK, ls="--", lw=1.0, zorder=1)
    axA.axhline(0.65, color=LIGHT, ls=":", lw=0.9, zorder=1)
    axA.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)

    for y, r in zip(ys, cox_rows):
        axA.plot([r["lo"], r["hi"]], [y, y], color=r["color"], lw=2.2, zorder=3)
        axA.plot([r["lo"], r["lo"]], [y - 0.11, y + 0.11], color=r["color"], lw=1.4, zorder=3)
        axA.plot([r["hi"], r["hi"]], [y - 0.11, y + 0.11], color=r["color"], lw=1.4, zorder=3)
        axA.scatter([r["hr"]], [y], s=62, color=r["color"], edgecolors="white", lw=0.7, zorder=4)
        if r["p"] < 0.001:
            p_txt = f"p = {r['p']:.1e}"
        elif r["p"] < 0.01:
            p_txt = f"p = {r['p']:.4f}"
        else:
            p_txt = f"p = {r['p']:.3f}"
        axA.text(
            2.62, y, f"{r['hr']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})\n{p_txt}",
            va="center", ha="left", fontsize=7.5, color=r["color"],
            fontweight="bold" if r["bold"] else "normal",
        )

    axA.set_xscale("log")
    axA.set_xlim(0.38, 2.52)
    axA.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0])
    axA.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.50", "0.75", "1.00", "1.50", "2.00"]))
    axA.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axA.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axA.set_yticks(ys)
    axA.set_yticklabels([r["label"] for r in cox_rows], fontsize=8.3, color=INK)
    axA.set_ylim(-0.65, 5.05)
    axA.set_xlabel("Multivariable Cox hazard ratio (95% CI)", fontsize=9.0, color=INK)
    axA.set_title("Stage-adjusted survival hazard\n(n = 253, 94 deaths)", fontsize=9.8, fontweight="bold", pad=8)
    axA.text(0.60, 4.78, "← Protective", fontsize=7.8, color=BLUE, ha="center", fontweight="bold")
    axA.text(1.65, 4.78, "Destructive →", fontsize=7.8, color=RED, ha="center", fontweight="bold")
    axA.tick_params(axis="x", labelsize=8.1)

    # ---------------- Panel B: Within-Stage AUROC + Clinical CV Gain ----------------
    b_labels = [
        f"Stage I\n(n={int(val.at['within_stage_Stage I','n'])})",
        f"Stage II\n(n={int(val.at['within_stage_Stage II','n'])})",
        f"Stage III–IV\n(n={int(val.at['within_stage_Stage III-IV','n'])})",
        "Clinical\nonly",
        "Clinical +\nscore > 0",
    ]
    b_vals = [
        float(val.at["within_stage_Stage I", "value"]),
        float(val.at["within_stage_Stage II", "value"]),
        float(val.at["within_stage_Stage III-IV", "value"]),
        float(val.at["cv5_clinical_only", "value"]),
        float(val.at["cv5_clinical_plus_frac_ho", "value"]),
    ]
    xs = np.array([0.0, 1.15, 2.30, 3.85, 5.00])
    cols = [BLUE, BLUE, BLUE, LIGHT, INK]
    axB.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    axB.axhline(0.5, color=MUTED, ls="--", lw=0.9, zorder=1)
    axB.axvline(3.08, color=LIGHT, ls=":", lw=1.0, zorder=1)
    axB.bar(xs, b_vals, width=0.72, color=cols, edgecolor=INK, linewidth=0.7, zorder=3)
    for x, v in zip(xs, b_vals):
        axB.text(x, v + 0.012, f"{v:.3f}" if x > 3.1 else f"{v:.2f}",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK)
    axB.annotate(
        "+0.075", xy=(5.00, b_vals[4] + 0.045), xytext=(4.10, 0.725),
        ha="center", fontsize=8.0, fontweight="bold", color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.95),
    )
    axB.text(1.15, 0.815, "Within-stage OOF score > 0", ha="center", fontsize=7.5, color=BLUE, fontweight="bold")
    axB.text(4.42, 0.815, "5-fold CV", ha="center", fontsize=7.5, color=INK, fontweight="bold")
    axB.set_xticks(xs)
    axB.set_xticklabels(b_labels, fontsize=7.5, color=INK)
    axB.set_xlim(-0.65, 5.65)
    axB.set_ylim(0.42, 0.855)
    axB.set_ylabel("Five-year survival AUROC", fontsize=9.0, color=INK)
    axB.set_title("Stratification within AJCC stages\nand clinical gain", fontsize=9.8, fontweight="bold", pad=8)
    axB.tick_params(axis="y", labelsize=8.2)

    # ---------------- Panel C: Destructive Group-10 Border Shift (Groups 11, 5, 0) ----------------
    sel_feats = [
        "PHISTONEH3", "P4EBP1", "ERK",
        "ECAD", "EGFR", "VGFR2", "IGF1R", "CK7", "P21", "BETA_TUBULIN",
    ]
    grps = [11, 5, 0]
    grp_labels = []
    for g in grps:
        sub = bdf[bdf["group"] == g]
        auc = float(sub["heldout_auroc"].iloc[0])
        n_adj = int(sub["n_adj"].iloc[0])
        grp_labels.append(f"Group {g}\n(AUROC {auc:.2f}\nn={n_adj:,})")

    piv_fc = bdf.pivot(index="feature", columns="group", values="log2fc").loc[sel_feats, grps]
    piv_b = bdf.pivot(index="feature", columns="group", values="beta").loc[sel_feats, grps]
    piv_p = bdf.pivot(index="feature", columns="group", values="p_adj").loc[sel_feats, grps]

    cmap = plt.get_cmap("coolwarm")
    vmax = 0.65
    norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)

    axC.grid(True, color=GRID, lw=0.6, zorder=0)
    axC.axhline(2.5, color=LIGHT, ls="--", lw=1.0, zorder=1)
    for i, feat in enumerate(sel_feats):
        for j, g in enumerate(grps):
            fc_val = float(piv_fc.at[feat, g])
            b_val = float(piv_b.at[feat, g])
            p_val = float(piv_p.at[feat, g])
            size = 55.0 + 250.0 * min(abs(fc_val) / vmax, 1.0)
            same_sign_strong = (p_val < 0.05) and (np.sign(fc_val) == np.sign(b_val)) and (abs(b_val) >= 1.0)
            axC.scatter(
                j, i, s=size, c=[cmap(norm(fc_val))],
                edgecolors=INK if same_sign_strong else "#777777",
                linewidths=1.4 if same_sign_strong else 0.6, zorder=4,
            )
            axC.text(
                j + 0.21, i, f"{fc_val:+.2f}", va="center", ha="left",
                fontsize=7.0, color=INK if abs(fc_val) >= 0.10 else MUTED,
                fontweight="bold" if same_sign_strong else "normal",
            )

    axC.set_xticks(range(len(grps)))
    axC.set_xticklabels(grp_labels, fontsize=7.8, color=INK)
    axC.set_xlim(-0.45, 2.82)
    axC.set_yticks(range(len(sel_feats)))
    axC.set_yticklabels([NICE.get(f, f) for f in sel_feats], fontsize=8.2, color=INK)
    axC.set_ylim(len(sel_feats) - 0.45, -0.6)
    axC.set_title("Group-10-adjacent destructive shift\n(n10 > 0, excluding Group 8)", fontsize=9.8, fontweight="bold", pad=8)

    sm_m = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_m.set_array([])
    cbar = fig.colorbar(sm_m, cax=cax)
    cbar.set_label("Univariate log2FC\n(adjacent vs. non-adjacent)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.6)

    # Shift axB/axC/cax slightly right to give Panel A's HR annotations clean breathing room
    posA = axA.get_position()
    posB = axB.get_position()
    posC = axC.get_position()
    posCb = cax.get_position()
    axA.set_position([posA.x0, posA.y0, posA.width * 0.84, posA.height])
    axB.set_position([posB.x0 + 0.035, posB.y0, posB.width * 0.98, posB.height])
    axC.set_position([posC.x0 + 0.035, posC.y0, posC.width * 0.98, posC.height])
    cax.set_position([posC.x0 + 0.035 + posC.width * 0.98 + 0.015, posCb.y0 + 0.07, posCb.width * 0.85, posCb.height * 0.86])

    for ax, letter, x in ((axA, "A", -0.35), (axB, "B", -0.20), (axC, "C", -0.26)):
        ax.text(x, 1.09, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK)

    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"fig_clinical_destructive.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
