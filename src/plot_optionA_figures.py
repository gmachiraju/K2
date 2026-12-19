"""
Regenerates all Option A (idx 41, score > 0 salience + all 12 cell groups on strict sample-level split)
figures and cohort short-list tables from notebooks/spatial-bio/outputs/optionA_sign/.

Original pre-Option-A figures are preserved in docs/backups/pre_optionA_sign_20261211/.

Generates (PDF + PNG in docs/Springer_Nature_LaTeX_Template/figures/):
  - fig2_cell_groups.{pdf,png}      (Panels D & E updated to symmetric score > 0 over all 254 biopsies)
  - fig4_group_features.{pdf,png}   (12-way OvR elastic net betas + all-12-group volcano bolding)
  - fig5_coupling.{pdf,png}         (13x34 spatial hexbin coupling across all 254 biopsies)
  - figA2_salience.{pdf,png}        (cosine distance + clean vector sample-level ROC for score > 0)
  - figA3_volcano.{pdf,png}         (3x4 volcano plots for all 12 groups, group g vs all other cells)
  - figA4_aic.{pdf,png}             (AIC sufficiency curves for ALL 12 groups + non-salient score <= 0)
  - figA5_shortlists.{pdf,png}      (per-group short-list dot matrix + updated cohort tiers)

Usage:
  python src/plot_optionA_figures.py
"""
import os
import pickle
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")
sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import fig2
import fig_common as fc
from feature_shortlist import elbow_k

OPT_DIR = os.path.join(fc.OUT, "optionA_sign")
ACTIVE_GROUPS = {0, 2, 4, 5, 6, 7}
ROWS_T1 = [0, 6, 2, 11, 10, 3, 9, 5, 4, 7, 1, 8]  # epithelial (mortality then survival), then non-epithelial (mortality then survival)
N_EPI = 7

UP, DOWN, MIXED = "#c8312b", "#2d6db5", "#9a9a9a"
INK, DARK, MID, LIGHT, GRID, SURFACE = "#0b0b0b", "#3f3e3b", "#7e7d78", "#c7c6bf", "#e6e5e0", "#fcfcfb"

NICE = {
    "STAT3_PY705": "pSTAT3 Y705", "ECAD": "E-cadherin", "NAKATPASE": "Na/K-ATPase",
    "PANKERATIN": "Pan-keratin", "MINORAXISLENGTH": "Minor axis", "MAJORAXISLENGTH": "Major axis",
    "CMET": "c-MET", "P4EBP1": "p4EBP1", "PGSK3BETA": "pGSK3β", "BETA_CATENIN": "β-catenin",
    "CYCLIN_B": "Cyclin B", "PHISTONEH3": "pHistone H3", "AREA_CELL": "Area",
    "PERIMETER": "Perimeter", "P21": "p21", "ERK1_2_PT202_PY204": "pERK1/2",
    "EGFR_PY1068": "pEGFR", "AMPHIREGULIN": "Amphiregulin", "BETA_TUBULIN": "β-tubulin",
    "ECCENTRICITY": "Eccentricity", "PHOSPHOTYROSINE": "pTyr",
}
NICE_VOL = {
    "AREA_CELL": "AREA CELL", "MAJORAXISLENGTH": "MAJOR AXIS\nLENGTH",
    "MINORAXISLENGTH": "MINOR AXIS\nLENGTH", "PHISTONEH3": "PHISTONE H3",
    "BETA_TUBULIN": "BETA\nTUBULIN", "BETA_CATENIN": "BETA\nCATENIN",
    "CYCLIN_B": "CYCLIN B", "PHOSPHOTYROSINE": "pTyr",
}


def human(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e3 else str(n)


def build_fig2(meta, sample_id=185):
    """Fig 2: A/D on signed example core (S185, showing both survival- and mortality-salient niches),
    B/C kernel & frequencies, E 3-way signed salience over ALL 254 biopsies."""
    from matplotlib.colors import TwoSlopeNorm

    print(f"\n=== Building Fig. 2 (S{sample_id} continuous signed prospect score in D; 3-way signed in E) ===", flush=True)
    model = fig2.load_model()
    G = fig2.example_graph(sample_id)
    ex = meta[meta["sample_id"] == sample_id].set_index("node")

    fig = plt.figure(figsize=(17.4, 14.5), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 2.4], hspace=0.12)
    top = gs[0].subgridspec(1, 4, width_ratios=[1, 1, 3.05, 2.35], wspace=0.05)
    axA1, axA2 = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    hx = top[2].subgridspec(2, 6, wspace=0.02, hspace=0.12)
    axH = [fig.add_subplot(hx[g // 6, g % 6]) for g in range(12)]
    dsp = top[3].subgridspec(1, 3, width_ratios=[1, 0.09, 1], wspace=0.12)
    axD1, caxD, axD2 = fig.add_subplot(dsp[0]), fig.add_subplot(dsp[1]), fig.add_subplot(dsp[2])
    low = gs[1].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.12)
    left = low[0].subgridspec(2, 1, height_ratios=[0.6, 1.6], hspace=0.28)
    axB = fig.add_subplot(left[0])
    cs = left[1].subgridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1.3, 1], wspace=0.08, hspace=0.0)
    axCg, axCt = fig.add_subplot(cs[0, 0]), fig.add_subplot(cs[1, 0])

    nodes = list(G.nodes)
    xy = np.array([G.nodes[n]["center_coord"] for n in nodes])
    ct = {n: G.nodes[n]["cell_type"] for n in nodes}
    fig2._map(axA1, G, [fc.CELL_TYPE_COLORS[int(ct[n]) - 1] for n in nodes], "Cell type")
    fig2._map(axA2, G, [fc.GROUP_COLORS[G.nodes[n]["concept"]] for n in nodes], "Cell group")
    for g, ax in enumerate(axH):
        fig2._hexbin(ax, G, g)

    # Panel D1: continuous signed prospect score (neutral score==0 in light gray; !=0 on black-white-teal ramp)
    scores = np.array([float(ex.at[n, "score_saved"]) for n in nodes])
    s_grp = np.array([int(G.nodes[n]["concept"]) for n in nodes])
    m_zero = scores == 0
    m_pos = scores > 0
    m_neg = scores < 0
    norm_sc = TwoSlopeNorm(vmin=-100.0, vcenter=0.0, vmax=100.0)
    from matplotlib.collections import LineCollection
    segs = [(G.nodes[i]["center_coord"], G.nodes[j]["center_coord"]) for i, j in G.edges]
    axD1.add_collection(LineCollection(segs, colors=(0.55, 0.55, 0.55, 0.14), linewidths=0.06, zorder=1))
    axD1.scatter(xy[m_zero, 0], xy[m_zero, 1], s=2.5, c="#dcdcdc", linewidths=0, zorder=2)
    sc_d1 = axD1.scatter(xy[m_pos, 0], xy[m_pos, 1], s=2.6, c=np.clip(scores[m_pos], -100, 100),
                         cmap=fc.OUTCOME_CMAP, norm=norm_sc, linewidths=0, zorder=3)
    axD1.scatter(xy[m_neg, 0], xy[m_neg, 1], s=3.0, c=np.clip(scores[m_neg], -100, 100),
                 cmap=fc.OUTCOME_CMAP, norm=norm_sc, linewidths=0, zorder=4)
    axD1.set_aspect("equal")
    axD1.axis("off")
    axD1.set_title("Signed prospect score", fontsize=11)

    cb = fig.colorbar(sc_d1, cax=caxD)
    cb.set_ticks([-100, 0, 100])
    cb.set_ticklabels(["−100\n(mort.)", "0", "+100\n(surv.)"])
    cb.ax.tick_params(labelsize=7.5, length=2, pad=2)
    pos_c = caxD.get_position()
    caxD.set_position([pos_c.x0 - 0.004, pos_c.y0 + 0.018, pos_c.width * 0.75, pos_c.height * 0.72])

    # Panel D2: all salient (score != 0) cells colored by cell group
    fig2._map(axD2, G, [fc.GROUP_COLORS[g] if sc != 0 else "lightgray" for g, sc in zip(s_grp, scores)],
              "Salient cells by group\n(score ≠ 0)")
    present = sorted(np.unique(s_grp).tolist())
    absent = sorted(set(range(12)) - set(present))
    print(f"  S{sample_id}: n={len(nodes)}, pos={m_pos.mean():.1%}, zero={m_zero.mean():.1%}, neg={m_neg.mean():.1%}, "
          f"mean={scores.mean():+.1f}, absent_groups={absent}", flush=True)

    n_sig, n_terms = fig2.panel_frequencies(axB, model)
    fig2.panel_kernel_graph(axCg, model)
    top_w = fig2.panel_kernel_table(axCt, model)
    fig2.panel_kernel_matrix(fig, cs[:, 1], model)

    # Panel E: ALL 254 biopsies under 3-way signed score (< 0, = 0, > 0)
    t_all = meta.assign(
        salience=np.where(meta["score_saved"] > 0, "> 0",
                          np.where(meta["score_saved"] < 0, "< 0", "= 0")),
        cell_type=meta["cell_type"].astype(int).astype(str),
    )
    sub = low[1].subgridspec(3, 2, hspace=0.58, wspace=0.72)
    specs = [
        ("salience", "cell_type", fc.CELL_TYPE_COLORS, "% cell type vs. salience"),
        ("group", "cell_type", fc.CELL_TYPE_COLORS, "% cell type per group"),
        ("cell_type", "group", fc.GROUP_COLORS, "% group per cell type"),
        ("salience", "group", fc.GROUP_COLORS, "% group vs. salience"),
        ("cell_type", "salience", fc.SIGNED_SALIENCE_COLORS, "% salience per cell type"),
        ("group", "salience", fc.SIGNED_SALIENCE_COLORS, "% salience per group"),
    ]
    sal_order = ["< 0", "= 0", "> 0"]
    axE = []
    for i, (row, col, cols, title) in enumerate(specs):
        ax = fig.add_subplot(sub[i // 2, i % 2])
        pct = pd.crosstab(t_all[row], t_all[col], normalize="index") * 100
        if col == "salience":
            pct = pct.reindex(columns=sal_order, fill_value=0.0)
        if row == "salience":
            pct = pct.reindex(index=sal_order)
        bottom = np.zeros(len(pct))
        for j, c in enumerate(pct.columns):
            ax.bar(range(len(pct)), pct[c], bottom=bottom, color=cols[j],
                   width=0.8 if len(pct) > 3 else 0.65, label=str(c))
            bottom += pct[c].to_numpy()
        ax.set_xticks(range(len(pct)), [str(v) for v in pct.index], fontsize=7 if len(pct) > 3 else 8)
        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=9)
        if i in (0, 3, 4):
            ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left", handlelength=1,
                      title={"cell_type": "Cell type", "group": "Group", "salience": "Score"}[col],
                      title_fontsize=6)
        axE.append(ax)

    for ax, letter, x, y in ((axA1, "A", -0.05, 1.12), (axD1, "D", -0.05, 1.12), (axB, "B", -0.06, 1.1),
                             (axCg, "C", -0.08, 1.0), (axE[0], "E", -0.55, 1.18)):
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=18, fontweight="bold")
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"fig2_cell_groups.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  S{sample_id} pos={m_pos.mean():.1%} neg={m_neg.mean():.1%}; saved fig2_cell_groups.{{pdf,png}} (B: {n_sig}/{n_terms})")


def build_fig4(betas_df, vol_df):
    """Fig 3 (file fig4_group_features): 12x34 OvR betas + DE bolding + within-group salience inner-circle overlay."""
    print("\n=== Building Fig. 3 (12-group OvR betas + within-group salience overlay) ===", flush=True)
    feats = list(betas_df.columns)
    groups = list(range(12))
    beta = betas_df.loc[[f"Group {g}" for g in groups], feats].to_numpy()
    sig = vol_df.pivot(index="group", columns="feature", values="sig").reindex(index=groups, columns=feats).fillna(False).astype(bool).to_numpy()
    l2fc = vol_df.pivot(index="group", columns="feature", values="log2fc").reindex(index=groups, columns=feats).to_numpy()
    disagree = sig & (np.sign(beta) != np.sign(l2fc)) & (beta != 0)
    print(f"  Significant bold entries: {int(sig.sum())}/{sig.size}; opposite sign to beta: {int(disagree.sum())}")

    # Load within-group salience betas (score > 0 vs score <= 0 inside the 6 [+] active groups)
    sal_path = os.path.join(OPT_DIR, "within_group_salience_betas.csv")
    sal_df = pd.read_csv(sal_path, index_col=0).reindex(columns=feats)
    vmax_sal = float(np.abs(sal_df.to_numpy()).max())
    cmap_mol = fc.MOL_CMAP
    norm_sal = matplotlib.colors.Normalize(vmin=-vmax_sal, vmax=vmax_sal)

    vmax = np.abs(beta).max()
    fig = plt.figure(figsize=(21.2, 12.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[40, 1.15], height_ratios=[1, 1], wspace=0.04, hspace=0.14)
    ax = fig.add_subplot(gs[:, 0])
    cax1 = fig.add_subplot(gs[0, 1])
    cax2 = fig.add_subplot(gs[1, 1])

    im = ax.imshow(beta, cmap=cmap_mol, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(feats)), feats, rotation=90, fontsize=11)
    ylabels = [f"Group {g} {'[+]' if g in ACTIVE_GROUPS else '[−]'}" for g in groups]
    ax.set_yticks(np.arange(len(groups)), ylabels, fontsize=12)
    ax.set_xticks(np.arange(len(feats) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(groups) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    sal_xs, sal_ys, sal_cs, sal_ss = [], [], [], []
    for i, g in enumerate(groups):
        is_act = g in ACTIVE_GROUPS
        for j, f in enumerate(feats):
            v = beta[i, j]
            y_txt = i - 0.18 if is_act else i
            ax.text(j, y_txt, f"{v:.2f}", ha="center", va="center", fontsize=8.0 if is_act else 8.5,
                    fontweight="bold" if sig[i, j] else "normal",
                    color="white" if abs(v) > 0.6 * vmax else INK, zorder=4)
            if sig[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False,
                                           edgecolor=INK, linewidth=2, zorder=3))
            if is_act:
                bs = float(sal_df.at[f"Group {g}", f])
                if abs(bs) >= 0.5:
                    sal_xs.append(j)
                    sal_ys.append(i + 0.21)
                    sal_cs.append(cmap_mol(norm_sal(bs)))
                    sal_ss.append(38.0 + 185.0 * min(abs(bs) / vmax_sal, 1.0))

    ax.scatter(sal_xs, sal_ys, s=sal_ss, c=sal_cs, edgecolors="#222222", linewidths=0.75, zorder=5)

    cbar1 = fig.colorbar(im, cax=cax1)
    cbar1.set_label("Cell color: 12-way OvR β\n(all cells of group vs. rest)", fontsize=10.5)
    sm_sal = plt.cm.ScalarMappable(cmap=cmap_mol, norm=norm_sal)
    sm_sal.set_array([])
    cbar2 = fig.colorbar(sm_sal, cax=cax2)
    cbar2.set_label("Inner circle ([+] rows): within-group\nsalience β (score > 0 vs. score ≤ 0)", fontsize=10.5)

    ax.set_title("Feature importance across all 12 cell groups ([+] 5-yr-survival-active; [−] <5-yr-survival-leaning)  ·  "
                 "inner circle ([+] rows) = within-group score > 0 vs. ≤ 0 β (|β| ≥ 0.5)  ·  bold box = DE sig.",
                 fontsize=11.8, loc="left", pad=10)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.94, bottom=0.18)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"fig4_group_features.{ext}")
        fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Plotted {len(sal_xs)} within-group salience circles (max |beta_sal|={vmax_sal:.2f}); saved fig4_group_features.{{pdf,png}}")


def build_fig5(coup_mean, coup_std):
    """Fig 4 (file fig5_coupling): 13x34 spatial hexbin coupling + within-group salience coupling inner-circle overlay."""
    print("\n=== Building Fig. 4 (spatial hexbin coupling + within-group salience overlay) ===", flush=True)
    def rlab(r):
        if r == "Prob_nonsalient":
            return "Non-salient (score ≤ 0)"
        g = int(r.split("_", 1)[1])
        return f"Group {g} {'[+]' if g in ACTIVE_GROUPS else '[−]'}"

    mean = coup_mean.copy()
    std = coup_std.copy()
    mean.index = [rlab(r) for r in mean.index]
    std.index = mean.index
    n_hi = int((std.to_numpy() > 0.3).sum())
    print(f"  Coupling entries with s.d. > 0.3: {n_hi}/{std.size}")

    sal_coup = pd.read_csv(os.path.join(OPT_DIR, "within_group_salience_coupling_mean.csv"), index_col=0)
    sal_coup.index = [rlab(r) for r in sal_coup.index]
    cmap_cw = plt.get_cmap("coolwarm")
    norm_cw = matplotlib.colors.Normalize(vmin=-1.0, vmax=1.0)

    g = sns.clustermap(mean, method="average", metric="correlation", cmap="coolwarm", vmin=-1, vmax=1,
                       linewidths=0.5, linecolor="gray", figsize=(20.5, 11.4), dendrogram_ratio=(0.06, 0.11),
                       cbar_pos=(0.015, 0.83, 0.012, 0.13),
                       cbar_kws={"label": "mean Pearson r", "ticks": [-1, -0.5, 0, 0.5, 1]})
    g.cax.yaxis.set_label_position("left")
    m_ord = mean.loc[g.data2d.index, g.data2d.columns]
    s_ord = std.loc[g.data2d.index, g.data2d.columns]
    ax = g.ax_heatmap

    sal_xs, sal_ys, sal_cs, sal_ss = [], [], [], []
    for i, rname in enumerate(m_ord.index):
        is_act = rname in sal_coup.index
        for j, cname in enumerate(m_ord.columns):
            y_txt = i + 0.30 if is_act else i + 0.50
            ax.text(j + 0.5, y_txt, f"{m_ord.iat[i, j]:.2f}", ha="center", va="center",
                    fontsize=7.6 if is_act else 8.0,
                    fontweight="bold" if s_ord.iat[i, j] > 0.3 else "normal", zorder=4)
            if is_act:
                rs = float(sal_coup.at[rname, cname])
                if abs(rs) >= 0.15:
                    sal_xs.append(j + 0.5)
                    sal_ys.append(i + 0.72)
                    sal_cs.append(cmap_cw(norm_cw(rs)))
                    sal_ss.append(30.0 + 140.0 * min(abs(rs), 1.0))

    ax.scatter(sal_xs, sal_ys, s=sal_ss, c=sal_cs, edgecolors="#222222", linewidths=0.7, zorder=5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10.5)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=10)
    ax.set_xlabel("Cell feature (hexbin mean)", fontsize=12)
    ax.set_ylabel("Predicted probability (hexbin mean)", fontsize=12)
    g.fig.suptitle(
        "Spatial coupling: background + value = all-cells P(group g) Pearson r  ·  "
        "inner circle ([+] rows) = within-group salience P(score > 0 | group g) Pearson r (|r| ≥ 0.15, same color scale)  ·  "
        "bold = s.d. > 0.3",
        fontsize=11.0, y=1.005, x=0.53,
    )
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"fig5_coupling.{ext}")
        g.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close("all")
    print(f"  Plotted {len(sal_xs)} within-group salience coupling circles; saved fig5_coupling.{{pdf,png}}")


def load_or_compute_ovr_roc():
    """Compute (and cache) exact held-out 12-way OvR ElasticNet ROC curves on the 51 fold-0 test biopsies."""
    cache = os.path.join(OPT_DIR, "ovr_12groups_roc.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)

    import glob
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import StratifiedKFold

    meta = pd.read_pickle(os.path.join(OPT_DIR, "cell_salience_table.pkl"))
    sids_all = np.array(sorted(meta["sample_id"].unique()))
    y_samp = np.array([int(meta.loc[meta["sample_id"] == s, "label"].iloc[0]) for s in sids_all])
    _, te_idx = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(sids_all, y_samp))
    te_sids = set(sids_all[te_idx].tolist())

    with open(os.path.join(OPT_DIR, "minmax_scaler_fold0.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(OPT_DIR, "ovr_12groups_model.pkl"), "rb") as f:
        ovr = pickle.load(f)

    X_list, g_list = [], []
    for p in sorted(glob.glob(os.path.join(fc.GRAPHS_DIR, "*.obj"))):
        sid = fc.sample_id(p)
        if sid not in te_sids:
            continue
        with open(p, "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        X_list.append(np.stack([np.asarray(G.nodes[n]["raw"], dtype=np.float32) for n in nodes]))
        g_list.append(np.array([int(G.nodes[n]["concept"]) for n in nodes], dtype=np.int16))

    X_te = scaler.transform(np.vstack(X_list)).astype(np.float32)
    y_te_g = np.concatenate(g_list)
    prob_te = ovr.predict_proba(X_te)

    fpr_grid = np.linspace(0.0, 1.0, 500)
    tprs, aucs = [], []
    ref_df = pd.read_csv(os.path.join(OPT_DIR, "ovr_12groups_metrics.csv"))
    for i, g in enumerate(ovr.classes_):
        yt = (y_te_g == g).astype(int)
        auc = float(roc_auc_score(yt, prob_te[:, i]))
        ref_auc = float(ref_df.loc[ref_df["group"].astype(str) == str(int(g)), "ovr_auroc"].iloc[0])
        assert abs(auc - ref_auc) < 1e-4, f"OvR AUROC mismatch for group {g}: {auc} vs {ref_auc}"
        fpr, tpr, _ = roc_curve(yt, prob_te[:, i])
        tprs.append(np.interp(fpr_grid, fpr, tpr))
        aucs.append(auc)

    tprs = np.asarray(tprs)
    out = dict(
        fpr=fpr_grid,
        tpr_macro=tprs.mean(axis=0),
        tpr_min=tprs.min(axis=0),
        tpr_max=tprs.max(axis=0),
        auroc_macro=float(np.mean(aucs)),
        auroc_min=float(np.min(aucs)),
        auroc_max=float(np.max(aucs)),
        per_group_auroc={int(g): a for g, a in zip(ovr.classes_, aucs)},
    )
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    print(f"  Computed & cached 12-way OvR ROC: macro={out['auroc_macro']:.3f} "
          f"(range {out['auroc_min']:.3f}-{out['auroc_max']:.3f})", flush=True)
    return out


def build_figA2(cos_df, roc_data):
    """Supp Fig 3: cosine distance (score > 0 vs score <= 0) + sample-level held-out ROC curves (12-way OvR + binary)."""
    print("\n=== Building Supp Fig. 3 (figA2_salience) ===", flush=True)
    ovr_roc = load_or_compute_ovr_roc()
    grp_vals = cos_df[(cos_df["kind"] == "group") & cos_df["cos_sign_vs_nonsign"].notna()]["cos_sign_vs_nonsign"].to_numpy()
    clu_vals = cos_df[(cos_df["kind"] == "cluster") & cos_df["cos_sign_vs_nonsign"].notna()]["cos_sign_vs_nonsign"].to_numpy()
    print(f"  Median cosine dist (score>0 vs <=0): clusters={np.median(clu_vals):.2e} (n={len(clu_vals)}), "
          f"active groups={np.median(grp_vals):.2e} (n={len(grp_vals)})")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.4, 4.8), facecolor="white",
                                   gridspec_kw={"width_ratios": [1.0, 1.48], "wspace": 0.28})
    for ax in (axA, axB):
        ax.set_facecolor(SURFACE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(DARK)
        ax.spines["bottom"].set_color(DARK)
        ax.grid(True, color=GRID, lw=0.6, zorder=0)

    # Panel A: violin + individual points
    sns.violinplot(data=[clu_vals, grp_vals], ax=axA, palette=[LIGHT, DARK], log_scale=True,
                   inner=None, cut=0.5, linewidth=1.0, saturation=1.0)
    rng = np.random.default_rng(0)
    axA.scatter(rng.normal(0, 0.05, len(clu_vals)), clu_vals, s=28, c=SURFACE, edgecolors=INK, lw=0.9, zorder=4)
    axA.scatter(rng.normal(1, 0.05, len(grp_vals)), grp_vals, s=34, c=INK, edgecolors="white", lw=0.6, zorder=4)
    axA.plot([-0.22, 0.22], [np.median(clu_vals)] * 2, color=INK, lw=2.0, zorder=5)
    axA.plot([0.78, 1.22], [np.median(grp_vals)] * 2, color="white", lw=2.0, zorder=5)
    axA.set_xticks([0, 1], [f"Within clusters\n(n={len(clu_vals)})", f"Within active groups\n(n={len(grp_vals)}; 6 groups = 0%)"])
    axA.set_ylabel("Cosine distance (mean score > 0 vs score ≤ 0)", fontsize=9)
    axA.set_title("Within-population salience separation", fontsize=10, fontweight="bold", pad=8)
    axA.tick_params(labelsize=8.2)

    # Panel B: 12-way OvR ElasticNet (macro + min-max range) vs binary score > 0 ROC curves
    axB.plot([0, 1], [0, 1], color=LIGHT, lw=1.0, ls=":", zorder=1)
    axB.fill_between(ovr_roc["fpr"], ovr_roc["tpr_min"], ovr_roc["tpr_max"],
                     color=INK, alpha=0.11, zorder=2,
                     label=f"12-way OvR range ({ovr_roc['auroc_min']:.3f}–{ovr_roc['auroc_max']:.3f})")
    axB.plot(ovr_roc["fpr"], ovr_roc["tpr_macro"], color=INK, ls="-", lw=2.4, zorder=4,
             label=f"12-way OvR ElasticNet (macro = {ovr_roc['auroc_macro']:.3f})")

    styles = [
        ("XGBoost", DARK, "-", 1.7),
        ("MLP", DARK, "--", 1.7),
        ("BLR", MID, "-.", 1.8),
    ]
    for mname, col, ls, lw in styles:
        d = roc_data[(mname, "real")]
        axB.plot(d["fpr"], d["tpr"], color=col, ls=ls, lw=lw, zorder=3,
                 label=f"{mname}, binary score > 0 ({d['auroc']:.3f})")
    perm_aucs = [roc_data[(m, "permuted")]["auroc"] for m, _, _, _ in styles]
    for idx_m, (mname, _, ls, _) in enumerate(styles):
        d = roc_data[(mname, "permuted")]
        axB.plot(d["fpr"], d["tpr"], color=LIGHT, ls=ls, lw=1.1, zorder=2,
                 label=f"Permuted controls ({min(perm_aucs):.3f}–{max(perm_aucs):.3f})" if idx_m == 0 else None)

    axB.set_xlim(-0.01, 1.01)
    axB.set_ylim(-0.01, 1.01)
    axB.set_xlabel("False positive rate", fontsize=9.2)
    axB.set_ylabel("True positive rate", fontsize=9.2)
    axB.set_title("Held-out prediction from 34 cell features (51 unseen biopsies)",
                  fontsize=10, fontweight="bold", pad=8)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.3)
    axB.tick_params(labelsize=8.2)

    for ax, letter, x in ((axA, "A", -0.15), (axB, "B", -0.12)):
        ax.text(x, 1.05, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", color=INK)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA2_salience.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved figA2_salience.{pdf,png}")


def build_figA3(vol_df):
    """Supp Fig 3: 3x4 volcano plots for all 12 cell groups (group g vs all other cells)."""
    print("\n=== Building Supp Fig. 3 (figA3_volcano) ===", flush=True)
    ALPHA, FC = 0.05, np.log2(1.5)
    st = vol_df.copy()
    st["x"] = st["log2fc"].abs()
    st["y"] = -np.log10(st["p_adj"].clip(lower=np.nextafter(0, 1), upper=1))
    fig, axs = plt.subplots(3, 4, figsize=(14.5, 10.5), gridspec_kw={"hspace": 0.38, "wspace": 0.22}, facecolor="white")
    for g, ax in zip(range(12), axs.ravel()):
        d = st[st["group"] == g]
        ns = d[~d["sig"]]
        ax.scatter(ns["x"], ns["y"], s=10, color="#8a8a8a", alpha=0.7, lw=0)
        sig = d[d["sig"]].sort_values(["y", "x"], ascending=False)
        xmax = max(d["x"].max() * 1.12, FC * 1.4)
        for k, (_, r) in enumerate(sig.iterrows()):
            c = UP if r["log2fc"] > 0 else DOWN
            ax.scatter(r["x"], r["y"], s=18, color=c, zorder=3)
            ty = 0.80 - 0.14 * k
            ax.annotate(NICE_VOL.get(r["feature"], r["feature"]), (r["x"], r["y"]),
                        xytext=(0.97, ty), textcoords="axes fraction",
                        ha="right", va="center", fontsize=7.6, color=c,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.6, shrinkA=0, shrinkB=3))
        ax.axhline(-np.log10(ALPHA), ls="--", lw=0.9, color="black")
        ax.axvline(FC, ls="--", lw=0.9, color="black")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-10, 345)
        tag = "[+]" if g in ACTIVE_GROUPS else "[−]"
        ax.set_title(f"Group {g} {tag}: n={human(int(d.n_case.iloc[0]))}", fontsize=10)
        ax.tick_params(labelsize=8)
        if g >= 8:
            ax.set_xlabel("|log2 fold change|", fontsize=9)
        if g % 4 == 0:
            ax.set_ylabel("-log10(FDR-adjusted p)", fontsize=9)
    fig.suptitle("Differential expression per cell group vs. all other cells (all 1.38M cells; [+] score > 0 active, [−] score ≤ 0)",
                 fontsize=13, y=0.945)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA3_volcano.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved figA3_volcano.{pdf,png}")


def build_figA4(aic_all):
    """Supp Fig 6: AIC feature sufficiency curves for ALL 12 cell groups + Non-salient (score <= 0)."""
    print("\n=== Building Supp Fig. 6 (figA4_aic, all 12 groups + non-salient) ===", flush=True)
    # 3x5 grid: Row 0 = mortality-active (0, 2, 4, 5, 6), Row 1 = 7 + survival (1, 3, 8, 9), Row 2 = 10, 11, -1 + 2 blank
    # Even cleaner: 3x5 with Row 0: 0, 2, 4, 5, 6; Row 1: 7 | 1, 3, 8, 9; Row 2: 10, 11, -1
    # Best: 4 rows x 4 cols? 13 panels in 3x5 (top 6 = mortality-active 0,2,4,5,6,7? No, 3x5 has 5 cols:
    # Row 0: groups 0, 2, 4, 5, 6; Row 1: group 7, 1, 3, 8, 9; Row 2: group 10, 11, non-salient (-1), hidden, hidden)
    # Better: sequential 0..11 in rows of 4 (3x4 = 12) + 1 centered panel or 3x5 with [0,1,2,3,4], [5,6,7,8,9], [10,11,-1]
    layout = [
        [0, 2, 4, 5, 6],
        [7, 1, 3, 8, 9],
        [10, 11, -1, None, None],
    ]
    fig, axs = plt.subplots(3, 5, figsize=(18.5, 10.2), gridspec_kw={"wspace": 0.45, "hspace": 0.42}, facecolor="white")
    for r, row in enumerate(layout):
        for c, g in enumerate(row):
            ax = axs[r, c]
            if g is None:
                ax.axis("off")
                continue
            k_sel, agg = elbow_k(aic_all[g])
            ks = np.array([d["k"] for d in agg])
            aic = np.array([d["aic"] for d in agg])
            thr = np.array([d["threshold"] for d in agg], dtype=float)
            span = max(aic.max() - aic.min(), 1e-12)
            scaled = (aic - aic.min()) / span
            col = "#7f7f7f" if g == -1 else fc.GROUP_COLORS[g]
            ax.plot(ks, scaled, "o-", color=col, ms=3.5, lw=1.6)
            ax.set_ylim(-0.05, 1.05)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.grid(color="#dddddd", lw=0.6)
            ax.tick_params(labelsize=7.5)
            if c == 0:
                ax.set_ylabel("Rescaled AIC (solid)", color=DARK, fontsize=8)
            ax2 = ax.twinx()
            ax2.plot(ks, thr, "x--", color=col, ms=3.5, lw=1.1, alpha=0.8)
            ax2.set_ylim(-0.05, 1.05)
            ax2.tick_params(labelsize=7.5, colors=MID)
            if c == 4 or (r == 2 and c == 2):
                ax2.set_ylabel("|β| mass (dashed)", color=MID, fontsize=8)
            if k_sel is not None:
                ax.axvline(k_sel, color=INK, ls=":", lw=1.3)
            if g == -1:
                ax.set_title(f"Non-salient (score ≤ 0; k={k_sel})", fontsize=9.2, fontweight="bold")
            else:
                tag = "[+]" if g in ACTIVE_GROUPS else "[−]"
                ax.set_title(f"Group {g} {tag} (k={k_sel})", fontsize=9.2)
            if r == 2 or (r == 1 and c >= 3):
                ax.set_xlabel("Number of features (k)", fontsize=8.5)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA4_aic.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved figA4_aic.{pdf,png}")


def compute_cohort_tiers_optionA(betas_df, coup_mean, el_df):
    """Recompute cohort-wide short-list tiers (Supplementary Table 1) from Option A outputs."""
    old_tiers = pd.read_csv(os.path.join(fc.OUT, "feature_shortlist_tiers.csv"), index_col=0)
    fold_votes = old_tiers["votes"].to_dict()  # fold-clean votes already came from score > 0!
    feats = list(betas_df.columns)
    aic_k_map = dict(zip(el_df["group"], el_df["aic_k"]))

    rows = []
    for g in range(12):
        k = int(aic_k_map[g])
        b = betas_df.loc[f"Group {g}", feats]
        pos = b[b > 0].sort_values(ascending=False).head(k)
        c = coup_mean.loc[f"Prob_{g}", feats]
        for f, bv in pos.items():
            cv = float(c[f])
            rows.append(dict(group=g, feature=f, aic_k=k, beta=float(bv), coupling=cv,
                             shortlisted=(cv > 0.0), fold_clean_votes=int(fold_votes.get(f, 0))))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(os.path.join(OPT_DIR, "cohort_shortlist_table_optionA.csv"), index=False)

    sl = tbl[tbl["shortlisted"]].groupby("feature").agg(
        n_groups=("group", "nunique"),
        groups=("group", lambda s: ",".join(str(x) for x in sorted(s.unique()))),
        coupling=("coupling", "mean"),
        votes=("fold_clean_votes", "max"),
    )
    sl["tier"] = np.select(
        [(sl["n_groups"] >= 2) & (sl["votes"] >= 4),
         (sl["n_groups"] >= 2) & (sl["coupling"] >= 0.5),
         sl["n_groups"] >= 2],
        [1, 2, 3], 4,
    )
    sl = sl.sort_values(["tier", "coupling"], ascending=[True, False])
    sl.to_csv(os.path.join(OPT_DIR, "cohort_shortlist_tiers_optionA.csv"))
    print("\n=== Option A Cohort-Wide Feature Short-List (Tiers 1-3) ===", flush=True)
    print(sl[sl["tier"] <= 3].to_string())
    return sl


def build_figA5(votes_df, tiers_df):
    """Supp Fig 4: per-group short-list dot matrix + updated cohort tiers."""
    print("\n=== Building Supp Fig. 4 (figA5_shortlists) ===", flush=True)
    cohort = list(tiers_df[tiers_df["tier"] <= 3].sort_values(["tier", "coupling"], ascending=[True, False]).index)
    short = votes_df[(votes_df["n_up"] >= 2) | (votes_df["n_down"] >= 2)]
    rest = list(short[~short["feature"].isin(cohort)].groupby("feature").size().sort_values(ascending=False).index)
    cols = cohort + rest
    V = votes_df.set_index(["group", "feature"])

    fig, ax = plt.subplots(figsize=(max(12.0, 0.55 * len(cols)), 6.4), facecolor="white")
    y_of = {g: i + (0.6 if i >= N_EPI else 0) for i, g in enumerate(ROWS_T1)}
    for g in ROWS_T1:
        y = y_of[g]
        for j, f in enumerate(cols):
            u, d = int(V.loc[(g, f), "n_up"]), int(V.loc[(g, f), "n_down"])
            if max(u, d) >= 2:
                c = UP if u >= 2 else DOWN
                ax.scatter(j, y, s=150 if max(u, d) == 3 else 85, color=c, zorder=3)
            elif u + d == 1:
                ax.scatter(j, y, s=55, facecolor="white", edgecolor=UP if u else DOWN, linewidth=1.4, zorder=3)
            elif u + d >= 2:
                ax.scatter(j, y, s=55, facecolor="white", edgecolor=MIXED, linewidth=1.4, zorder=3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([NICE.get(f, f) for f in cols], rotation=60, ha="right", fontsize=8.8)
    for lbl, f in zip(ax.get_xticklabels(), cols):
        if f in cohort and tiers_df.loc[f, "tier"] == 1:
            lbl.set_fontweight("bold")
    ax.set_yticks([y_of[g] for g in ROWS_T1])
    ax.set_yticklabels([f"Group {g} {'[+]' if g in ACTIVE_GROUPS else '[−]'}" for g in ROWS_T1], fontsize=9.2)
    for g in ROWS_T1:
        ax.scatter(-0.95, y_of[g], marker="s", s=70, color=fc.GROUP_COLORS[g], clip_on=False, zorder=4)
    ax.set_xlim(-1.3, len(cols) - 0.5)
    ax.set_ylim(y_of[ROWS_T1[-1]] + 0.7, -1.6)
    ax.axhline((y_of[ROWS_T1[N_EPI - 1]] + y_of[ROWS_T1[N_EPI]]) / 2, color="black", lw=0.8)
    ax.text(len(cols) - 0.35, (y_of[ROWS_T1[0]] + y_of[ROWS_T1[N_EPI - 1]]) / 2, "epithelial", rotation=270,
            va="center", ha="left", fontsize=9, color="#52514e")
    ax.text(len(cols) - 0.35, (y_of[ROWS_T1[N_EPI]] + y_of[ROWS_T1[-1]]) / 2, "non-epithelial", rotation=270,
            va="center", ha="left", fontsize=9, color="#52514e")
    bounds = [0] + list(np.cumsum([sum(tiers_df.loc[cohort, "tier"] == t) for t in (1, 2, 3)])) + [len(cols)]
    for t, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), start=1):
        if b > a:
            ax.text((a + b - 1) / 2, -1.1, f"tier {t}" if t <= 3 else "group-specific", ha="center",
                    fontsize=8.8, color="#52514e")
        if a:
            ax.axvline(a - 0.5, color="black", lw=0.8)
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    handles = [
        Line2D([], [], marker="o", ls="", color=UP, ms=9, label="short-listed, higher"),
        Line2D([], [], marker="o", ls="", color=DOWN, ms=9, label="short-listed, lower"),
        Line2D([], [], marker="o", ls="", color="black", ms=11, label="all three analyses agree"),
        Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=7, label="one analysis only"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=MIXED, ms=7, label="analyses disagree"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5, frameon=False, fontsize=8.5)
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA5_shortlists.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  Saved figA5_shortlists.{pdf,png}")


def main():
    meta = pd.read_pickle(os.path.join(OPT_DIR, "cell_salience_table.pkl"))
    betas_df = pd.read_csv(os.path.join(OPT_DIR, "betas_12groups.csv"), index_col=0)
    vol_df = pd.read_csv(os.path.join(OPT_DIR, "volcano_12groups.csv"))
    coup_mean = pd.read_csv(os.path.join(OPT_DIR, "coupling_mean.csv"), index_col=0)
    coup_std = pd.read_csv(os.path.join(OPT_DIR, "coupling_std.csv"), index_col=0)
    cos_df = pd.read_csv(os.path.join(OPT_DIR, "salience_cosine_distances.csv"))
    el_df = pd.read_csv(os.path.join(OPT_DIR, "aic_elbows.csv"))
    votes_df = pd.read_csv(os.path.join(OPT_DIR, "group_shortlist_votes_optionA.csv"))
    with open(os.path.join(OPT_DIR, "salience_binary_roc.pkl"), "rb") as f:
        roc_data = pickle.load(f)
    with open(os.path.join(OPT_DIR, "aic_12groups.pkl"), "rb") as f:
        aic_all = pickle.load(f)

    build_fig2(meta)
    build_fig4(betas_df, vol_df)
    build_fig5(coup_mean, coup_std)
    build_figA2(cos_df, roc_data)
    build_figA3(vol_df)
    build_figA4(aic_all)
    tiers_df = compute_cohort_tiers_optionA(betas_df, coup_mean, el_df)
    build_figA5(votes_df, tiers_df)
    print("\n=== ALL 7 OPTION A FIGURES GENERATED ===")


if __name__ == "__main__":
    main()
