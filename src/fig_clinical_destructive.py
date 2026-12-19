"""
Main Fig. 7: Clinical AJCC-stage validation, destructive Group-10-border signature,
and spatial visualization of destructive Group-10 nests in a class-0 (<5-year survival) biopsy.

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
  D  Spatial architecture of destructive Group-10 nests and their Group-10-adjacent border cells in
     class-0 biopsy S19 (AJCC Stage IA squamous, deceased at 10.7 months; 33.7% Group 10, 0% Group 8):
     (left) full core highlighting Group 10 nests and Group-10-adjacent border cells in Groups 0, 5, 11;
     (middle) zoomed tumor-border interface showing Group 10 nests abutting Group 0 and Group 5 cells;
     (right) single-cell raw p4EBP1 expression (percentile-clipped) across the same biopsy core.

Writes docs/Springer_Nature_LaTeX_Template/figures/fig_clinical_destructive.{pdf,png}.

Usage:
  python src/fig_clinical_destructive.py
"""
import os
import pickle
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

import fig_common as fc

OPT = os.path.join(fc.OUT, "optionA_sign")
CLINICAL_CSV = os.path.join(fc.HAZY_DATA, "GE_Lung", "full_clinical.csv")
META_PKL = os.path.join(OPT, "cell_salience_table.pkl")
COUNTS_PKL = os.path.join(fc.OUT, "prospect_neighbor_counts.pkl")
VAL_CSV = os.path.join(OPT, "clinical_stage_validation.csv")
LASSO_CSV = os.path.join(OPT, "clinical_boundary_lasso.csv")
BORDER_CSV = os.path.join(OPT, "group10_border_summary.csv")
BETAS_CSV = os.path.join(OPT, "betas_12groups.csv")

EXAMPLE_C0_SID = 19  # AJCC Stage IA squamous, deceased at 10.7 months, 33.7% Group 10, 0% Group 8

INK, DARK, MUTED, LIGHT, GRID, SURFACE = "#111111", "#333333", "#666666", "#b8b8b4", "#e6e6e2", "#fcfcfb"
GOLD, GOLD_TXT, MORT = fc.CLASS1_COLOR, "#9A7200", fc.CLASS0_COLOR  # survival-salient (#C99700), mortality-salient (#1a1a1a)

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
        ("Survival-salient score > 0\n(per s.d.)", "frac_pos", GOLD, True, "o", GOLD, GOLD_TXT),
        ("Mortality-salient Group 10\n(per s.d.)", "g10", MORT, True, "o", MORT, MORT),
        ("All score < 0 combined\n(per s.d.)", "frac_neg", MUTED, False, "o", MUTED, MUTED),
        ("Group 8 (74% of score < 0)\n(per s.d.)", "g8", MUTED, False, "o", MUTED, MUTED),
    ]
    stage_row = None
    for label, col, color, sig_color, mk, mfc, txt_color in specs:
        z = (dfm[col] - dfm[col].mean()) / dfm[col].std()
        X = pd.concat([z.rename("z"), dfm[["stage_ord", "is_A", "is_S", "age_z", "sex"]]], axis=1)
        fit = PHReg(dfm["survival"], X, status=dfm["event"]).fit()
        ci = fit.conf_int()
        rows.append(dict(
            label=label, hr=float(np.exp(fit.params[0])),
            lo=float(np.exp(ci[0, 0])), hi=float(np.exp(ci[0, 1])),
            p=float(fit.pvalues[0]), color=color, txt_color=txt_color, bold=sig_color, marker=mk, mfc=mfc,
        ))
        if col == "frac_pos":
            stage_row = dict(
                label="AJCC Stage\n(per stage, benchmark)", hr=float(np.exp(fit.params[1])),
                lo=float(np.exp(ci[1, 0])), hi=float(np.exp(ci[1, 1])),
                p=float(fit.pvalues[1]), color=DARK, txt_color=DARK, bold=True, marker="D", mfc="white",
            )
    rows.append(stage_row)
    return rows


def load_example_c0(sid=EXAMPLE_C0_SID):
    graph_path = None
    for pat in (f"S{sid}_joint_concept.obj", f"S{sid}.obj"):
        p = os.path.join(fc.GRAPHS_DIR, pat)
        if os.path.exists(p):
            graph_path = p
            break
    with open(graph_path, "rb") as f:
        G = pickle.load(f)
    counts = pd.read_pickle(COUNTS_PKL)
    sub_c = counts[counts["sample_id"] == sid].set_index("node")
    feats = list(pd.read_csv(BETAS_CSV, index_col=0).columns)
    p4_idx = feats.index("P4EBP1")

    nodes = sorted(G.nodes)
    xy = np.array([G.nodes[n]["center_coord"] for n in nodes], dtype=np.float32)
    grp = np.array([int(G.nodes[n]["concept"]) for n in nodes], dtype=np.int16)
    n10 = sub_c.reindex(nodes)["n10"].to_numpy(dtype=np.int32)
    p4 = np.array([float(G.nodes[n]["raw"][p4_idx]) for n in nodes], dtype=np.float32)
    segs = [(G.nodes[i]["center_coord"], G.nodes[j]["center_coord"]) for i, j in G.edges]
    return xy, grp, n10, p4, segs


def find_best_zoom_box(xy, grp, n10, box_frac=0.34):
    """Find a square zoom window maximizing co-presence of Group 10 nests and Group 0/5/11 border cells."""
    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    w = (xmax - xmin) * box_frac
    h = (ymax - ymin) * box_frac
    is_g10 = grp == 10
    is_b0 = (grp == 0) & (n10 > 0)
    is_b5 = (grp == 5) & (n10 > 0)
    best_score, best_box = -1.0, (xmin, ymin, xmin + w, ymin + h)
    for x0 in np.linspace(xmin, xmax - w, 24):
        for y0 in np.linspace(ymin, ymax - h, 24):
            in_box = (xy[:, 0] >= x0) & (xy[:, 0] <= x0 + w) & (xy[:, 1] >= y0) & (xy[:, 1] <= y0 + h)
            c10 = int((in_box & is_g10).sum())
            c0 = int((in_box & is_b0).sum())
            c5 = int((in_box & is_b5).sum())
            score = min(c10, 260) * 1.0 + min(c0, 180) * 1.5 + min(c5, 90) * 2.5
            if c10 >= 80 and c0 >= 40 and c5 >= 20 and score > best_score:
                best_score = score
                best_box = (x0, y0, x0 + w, y0 + h)
    return best_box


def main():
    cox_rows = compute_cox_rows()
    val = pd.read_csv(VAL_CSV).set_index("analysis")
    ldf = pd.read_csv(LASSO_CSV).set_index("model")
    bdf = pd.read_csv(BORDER_CSV)
    xy, grp, n10, p4, segs = load_example_c0(EXAMPLE_C0_SID)
    zx0, zy0, zx1, zy1 = find_best_zoom_box(xy, grp, n10, box_frac=0.34)

    fig = plt.figure(figsize=(16.2, 9.8), facecolor="white")
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.00], hspace=0.33)
    gs_top = gs_outer[0].subgridspec(1, 4, width_ratios=[1.24, 1.44, 1.32, 0.07], wspace=0.44)
    gs_bot = gs_outer[1].subgridspec(1, 4, width_ratios=[1.15, 1.15, 1.15, 0.06], wspace=0.14)

    axA = fig.add_subplot(gs_top[0, 0])
    axB = fig.add_subplot(gs_top[0, 1])
    axC = fig.add_subplot(gs_top[0, 2])
    caxC = fig.add_subplot(gs_top[0, 3])

    axD1 = fig.add_subplot(gs_bot[0, 0])
    axD2 = fig.add_subplot(gs_bot[0, 1])
    axD3 = fig.add_subplot(gs_bot[0, 2])
    caxD = fig.add_subplot(gs_bot[0, 3])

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
        axA.scatter(
            [r["hr"]], [y], s=58 if r["marker"] == "D" else 62, marker=r["marker"],
            facecolor=r["mfc"], edgecolors=r["color"] if r["mfc"] == "white" else "white",
            lw=1.4 if r["mfc"] == "white" else 0.7, zorder=4,
        )
        if r["p"] < 0.001:
            p_txt = f"p = {r['p']:.1e}"
        elif r["p"] < 0.01:
            p_txt = f"p = {r['p']:.4f}"
        else:
            p_txt = f"p = {r['p']:.3f}"
        axA.text(
            2.62, y, f"{r['hr']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})\n{p_txt}",
            va="center", ha="left", fontsize=7.5, color=r["txt_color"],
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
    axA.text(0.60, 4.78, "← Protective", fontsize=7.8, color=GOLD_TXT, ha="center", fontweight="bold")
    axA.text(1.65, 4.78, "Destructive →", fontsize=7.8, color=MORT, ha="center", fontweight="bold")
    axA.tick_params(axis="x", labelsize=8.1)

    # ---------------- Panel B: Within-Stage AUROC + 5x5 CV Clinical Gain + KM Bayes Ceiling ----------------
    from plot_verification_summary import compute_km_bayes_ceiling
    bayes_ceil, _, _, _ = compute_km_bayes_ceiling()

    b_labels = [
        f"Stage I\n(n={int(val.at['within_stage_Stage I','n'])})",
        f"Stage II\n(n={int(val.at['within_stage_Stage II','n'])})",
        f"Stage III–IV\n(n={int(val.at['within_stage_Stage III-IV','n'])})",
        "Clin.\nonly",
        "+ flag\nfrac",
        "+ bnd &\nkernel",
        "+ full\ntopo",
    ]
    b_vals = [
        float(val.at["within_stage_Stage I", "value"]),
        float(val.at["within_stage_Stage II", "value"]),
        float(val.at["within_stage_Stage III-IV", "value"]),
        float(ldf.at["clinical_only", "auroc_mean"]),
        float(ldf.at["clinical_plus_frac", "auroc_mean"]),
        float(ldf.at["clinical_plus_boundaries_kernel", "auroc_mean"]),
        float(ldf.at["clinical_plus_full_topo_ridge", "auroc_mean"]),
    ]
    b_errs = [
        0.0, 0.0, 0.0,
        float(ldf.at["clinical_only", "auroc_sd"]),
        float(ldf.at["clinical_plus_frac", "auroc_sd"]),
        float(ldf.at["clinical_plus_boundaries_kernel", "auroc_sd"]),
        float(ldf.at["clinical_plus_full_topo_ridge", "auroc_sd"]),
    ]
    xs = np.array([0.0, 0.96, 1.92, 3.22, 4.18, 5.14, 6.10])
    cols = [GOLD, GOLD, GOLD, "#c8c8c4", "#92928e", "#525250", MORT]
    axB.axhspan(bayes_ceil, 0.895, color="#ecece8", zorder=0)
    axB.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    axB.axhline(0.50, color=MUTED, ls="--", lw=0.9, zorder=1)
    axB.axhline(bayes_ceil, color="#333333", ls="-", lw=1.15, zorder=2)
    axB.axvline(2.57, color=LIGHT, ls=":", lw=1.0, zorder=1)
    axB.bar(xs, b_vals, width=0.66, color=cols, edgecolor=INK, linewidth=0.7, zorder=3)
    axB.errorbar(xs[3:], b_vals[3:], yerr=b_errs[3:], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.3, zorder=4)
    for i, (x, v, e) in enumerate(zip(xs, b_vals, b_errs)):
        axB.text(x, v + e + 0.010, f"{v:.3f}" if i >= 3 else f"{v:.2f}",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=INK)
    delta_full = b_vals[6] - b_vals[3]
    axB.annotate(
        f"+{delta_full:.3f}", xy=(xs[6], b_vals[6] + b_errs[6] + 0.042), xytext=(xs[4] + 0.15, 0.784),
        ha="center", fontsize=7.3, fontweight="bold", color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.95),
    )
    axB.text(0.96, 0.788, "Within-stage\nOOF score > 0", ha="center", va="bottom", fontsize=6.9, color=GOLD_TXT, fontweight="bold")
    axB.text(4.66, 0.808, "5×5 CV (nested)", ha="center", va="bottom", fontsize=6.9, color=INK, fontweight="bold")
    axB.text(3.05, bayes_ceil + 0.008, f"KM Bayes ceiling ({bayes_ceil:.2f})",
             ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#222222")
    axB.set_xticks(xs)
    axB.set_xticklabels(b_labels, fontsize=6.4, color=INK)
    axB.set_xlim(-0.56, 6.66)
    axB.set_ylim(0.42, 0.885)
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
    cbarC = fig.colorbar(sm_m, cax=caxC)
    cbarC.set_label("Univariate log2FC\n(adjacent vs. non-adjacent)", fontsize=8.0)
    cbarC.ax.tick_params(labelsize=7.6)

    # Shift top row slightly to give Panel A HR annotations clean room
    posA, posB, posC, posCb = axA.get_position(), axB.get_position(), axC.get_position(), caxC.get_position()
    axA.set_position([posA.x0, posA.y0, posA.width * 0.84, posA.height])
    axB.set_position([posB.x0 + 0.035, posB.y0, posB.width * 0.98, posB.height])
    axC.set_position([posC.x0 + 0.035, posC.y0, posC.width * 0.98, posC.height])
    caxC.set_position([posC.x0 + 0.035 + posC.width * 0.98 + 0.015, posCb.y0 + 0.03, posCb.width * 0.85, posCb.height * 0.88])

    # ---------------- Panel D: Spatial Group-10 Nests & Borders in Class-0 Biopsy S19 ----------------
    col_bg = "#dfdfd9"
    col_g10 = fc.GROUP_COLORS[10]
    col_g0 = fc.GROUP_COLORS[0]
    col_g5 = fc.GROUP_COLORS[5]
    col_g11 = fc.GROUP_COLORS[11]

    m_g10 = grp == 10
    m_b0 = (grp == 0) & (n10 > 0)
    m_b5 = (grp == 5) & (n10 > 0)
    m_b11 = (grp == 11) & (n10 > 0)
    m_other = ~(m_g10 | m_b0 | m_b5 | m_b11)

    def draw_nests(ax, s_bg=3.5, s_fg=6.5, edge_alpha=0.14, edge_lw=0.06, zoom=False):
        ax.set_facecolor("white")
        ax.add_collection(LineCollection(segs, colors=(0.55, 0.55, 0.55, edge_alpha), linewidths=edge_lw, zorder=1))
        ax.scatter(xy[m_other, 0], xy[m_other, 1], s=s_bg, c=col_bg, linewidths=0, zorder=2)
        ax.scatter(xy[m_g10, 0], xy[m_g10, 1], s=s_fg, c=[col_g10], linewidths=0, zorder=3)
        ax.scatter(xy[m_b0, 0], xy[m_b0, 1], s=s_fg * 1.15, c=[col_g0], linewidths=0, zorder=4)
        ax.scatter(xy[m_b5, 0], xy[m_b5, 1], s=s_fg * 1.25, c=[col_g5], edgecolors=INK if zoom else "none", linewidths=0.25 if zoom else 0, zorder=5)
        if m_b11.any():
            ax.scatter(xy[m_b11, 0], xy[m_b11, 1], s=s_fg * 1.35, c=[col_g11], edgecolors=INK, linewidths=0.35, zorder=6)
        ax.set_aspect("equal")
        ax.axis("off")

    # D1: Full biopsy core S19
    draw_nests(axD1, s_bg=3.8, s_fg=5.2, edge_alpha=0.14, edge_lw=0.06, zoom=False)
    rect = patches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, linewidth=1.3, edgecolor=INK, facecolor="none", ls="--", zorder=8)
    axD1.add_patch(rect)
    axD1.set_title(
        f"Class 0 (<5-yr survival): S{EXAMPLE_C0_SID}\nStage IA squamous, died at 10.7 mo (33.7% Group 10)",
        fontsize=9.2, fontweight="bold", pad=6,
    )

    # D2: Zoomed interface of S19
    draw_nests(axD2, s_bg=18.0, s_fg=28.0, edge_alpha=0.22, edge_lw=0.25, zoom=True)
    axD2.set_xlim(zx0, zx1)
    axD2.set_ylim(zy0, zy1)
    for sp in axD2.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linestyle("--")
        sp.set_linewidth(1.1)
    axD2.set_xticks([])
    axD2.set_yticks([])
    axD2.axis("on")
    axD2.set_title("Zoomed destructive interface\n(Group 10 nests bordering Groups 0 & 5)", fontsize=9.2, fontweight="bold", pad=6)

    # Shared legend under D1–D2
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_g10, markersize=7.5, label=f"Group 10 nest (n={m_g10.sum():,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_g0, markersize=7.5, label=f"Group 0 bordering G10 (n={m_b0.sum():,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_g5, markeredgecolor=INK, markeredgewidth=0.4, markersize=7.5, label=f"Group 5 bordering G10 (n={m_b5.sum():,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_g11, markeredgecolor=INK, markeredgewidth=0.4, markersize=7.5, label=f"Group 11 bordering G10 (n={m_b11.sum()})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_bg, markersize=7.0, label="Other cells (0% Group 8)"),
    ]
    axD1.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(1.08, -0.02),
        ncol=5, frameon=False, fontsize=7.8, handletextpad=0.35, columnspacing=1.0,
    )

    # D3: Raw p4EBP1 expression on exact same biopsy S19!
    axD3.set_facecolor("white")
    axD3.add_collection(LineCollection(segs, colors=(0.55, 0.55, 0.55, 0.14), linewidths=0.06, zorder=1))
    p_lo, p_hi = np.percentile(p4, [5, 95])
    norm_p4 = matplotlib.colors.Normalize(vmin=p_lo, vmax=p_hi)
    sc_p4 = axD3.scatter(xy[:, 0], xy[:, 1], s=4.8, c=p4, cmap="magma_r", norm=norm_p4, linewidths=0, zorder=2)
    rect3 = patches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, linewidth=1.1, edgecolor=INK, facecolor="none", ls="--", zorder=5)
    axD3.add_patch(rect3)
    axD3.set_aspect("equal")
    axD3.axis("off")
    axD3.set_title(f"In situ p4EBP1 intensity (S{EXAMPLE_C0_SID})\n(5th–95th percentile; aligns with Group 10 nests)", fontsize=9.2, fontweight="bold", pad=6)

    cbarD = fig.colorbar(sc_p4, cax=caxD)
    cbarD.set_label("Raw p4EBP1 intensity", fontsize=8.0)
    cbarD.ax.tick_params(labelsize=7.5)
    posD3, posCd = axD3.get_position(), caxD.get_position()
    caxD.set_position([posD3.x1 + 0.012, posCd.y0 + 0.04, posCd.width * 0.9, posCd.height * 0.80])

    # Panel letters
    for ax, letter, x, y in (
        (axA, "A", -0.35, 1.09),
        (axB, "B", -0.20, 1.09),
        (axC, "C", -0.26, 1.09),
        (axD1, "D", -0.10, 1.07),
    ):
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK)

    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"fig_clinical_destructive.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
