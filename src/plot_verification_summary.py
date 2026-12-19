"""One-figure summary of the fold-clean verification experiments (paper Fig., Results 3.8).

Reads existing outputs only (no refitting):
  symmetric_*.csv, hypothesis_*.csv  cell filters + nulls; unflagged / +fraction / weighted; Pythia
                                     marker filtering (input-filtered sentences), every arm
                                     (run_symmetric_saliency.py, plain and --hypothesis-tests)
  feature_selection_results.csv                     raw-marker filtering (run_feature_selection.py)
  prospector_evidence_permutation.csv               fraction-alone / composition-alone reference lines
Writes outputs/fig_verification_summary.{png,pdf,csv}; the CSV is the table view of the figure.

Usage: python src/plot_verification_summary.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks", "spatial-bio", "outputs")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "Springer_Nature_LaTeX_Template", "figures")
CLINICAL_CSV = "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung/GE_Lung/full_clinical.csv"
SOURCES = {"raw": ("Raw markers (34)", "o", "raw34d"),
           # Pythia on clean embeddings (mean over gene words; WORKLOG_2026-11-29), sentence formats A and B.
           # Raw + Pythia concatenations are in the text only. Pythia marker-filter rows tabled (no clean re-embedding).
           "pythia-A": ("Pythia-160m, format A", "s", "c2s:pythia-160m-clean-nophospho"),
           "pythia-B": ("Pythia-160m, format B", "^", "c2s:pythia-160m-clean-nophospho-zpos")}
# kw-cohort: cohort centroids, so a sample enters only via its concept frequencies (composition);
# kw-patient: the sample's own per-concept centroids (expression organized by concept)
ARMS = {"mean": "Mean pooling", "kw-patient": "Per-sample concept centroids",
        "kw-cohort": "Concept composition (cohort centroids)"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# Grayscale, marker-driven: predictor = marker shape; summary (arm) = fill. Group colors are reserved for cell groups.
ARM_FILL = {"mean": SURFACE, "kw-patient": INK, "kw-cohort": "#a3a3a0"}

# (block, row label, key); key is resolved per source/arm by fold_series()
ROWS = [
    ("Which cells?", "All cells", "all"),
    ("Which cells?", "Flagged cells (score > 0)", "prospector"),
    ("Which cells?", "Random cells, same count", "null-random"),
    ("Which cells?", "Random cells, flagged concept mix", "null-concept"),
    ("Which cells?", "Unflagged cells (score ≤ 0)", "non-prospector"),
    ("Which cells?", "Unflagged down-weighted, λ = 0.3", "weighted-0.3"),
    ("Which cells?", "Unflagged down-weighted, λ = 0.1", "weighted-0.1"),
    ("Which markers?", "Prospector short-list markers", "markers-prospector"),
    ("Which markers?", "Random marker sets", "markers-random"),
    ("Which markers?", "Flagged cells + short-list markers", "markers-prospector-flagged"),
    ("Flags as a measurement", "Flagged cells + fraction flagged", "prospector+frac"),
    ("Flags as a measurement", "All cells + fraction flagged", "all+frac"),
]


def _csv(name):
    return pd.read_csv(os.path.join(OUT, name))


def _results():
    """Every symmetric_/hypothesis_ CSV, one row per (source, arm, variant, seed, fold); symmetric wins ties."""
    import glob

    files = sorted(glob.glob(os.path.join(OUT, "symmetric_*.csv"))) + sorted(glob.glob(os.path.join(OUT, "hypothesis_*.csv")))
    files = [f for f in files if not f.endswith("symmetric_results_all.csv")]  # a concat of the others
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return d.drop_duplicates(["source", "arm", "variant", "seed", "fold"])


RESULTS = None


def _per_fold(d):
    """Mean over seeds/random sets within a fold -> Series indexed by fold."""
    return d.groupby("fold").auroc.mean()


def fold_series(src, arm, key):
    """Per-fold AUROC for one bar, or None if that combination was not run."""
    global RESULTS
    if RESULTS is None:
        RESULTS = _results()
    R, source = RESULTS, SOURCES[src][2]
    if key.startswith("markers-"):
        cells = "score>0" if key.endswith("flagged") else "all"
        if src.startswith("pythia"):
            variant = "prospector" if cells == "score>0" else "all"
            names = ["shortlist"] if "prospector" in key else ["rand0", "rand1", "rand2"]
            d = R[R.source.isin([f"{source}-{n}" for n in names]) & (R.arm == arm) & (R.variant == variant)]
        elif src == "raw":
            d = _csv("feature_selection_results.csv")
            sel = d.selection.eq("prospector") if "prospector" in key else d.selection.str.startswith("random")
            d = d[sel & (d.k == 10) & (d.cells == cells) & (d.arm == arm)]
        else:
            return None
    else:
        d = R[(R.source == source) & (R.arm == arm) & (R.variant == key)]
    return _per_fold(d) if len(d) else None


def collect():
    recs = []
    for block, label, key in ROWS:
        for arm in ARMS:
            for src in SOURCES:
                s = fold_series(src, arm, key)
                if s is None:
                    continue
                recs.append(dict(block=block, row=label, arm=arm, source=src, n_folds=len(s),
                                 auroc_mean=s.mean(), auroc_sd=s.std(ddof=1)))
    return pd.DataFrame(recs)


def self_check(df):
    # Plotted means must reproduce the numbers already reported in the worklog / Table 1.
    get = lambda r, a, s: df[(df.row == r) & (df.arm == a) & (df.source == s)].auroc_mean.item()
    assert abs(get("All cells", "mean", "raw") - 0.576) < 1e-3
    # Pythia values: clean A / B, read directly from the hypothesis_ CSVs on 2026-11-29
    assert abs(get("Flagged cells + fraction flagged", "kw-cohort", "pythia-A") - 0.7152) < 1e-3
    assert abs(get("All cells", "kw-patient", "pythia-B") - 0.6748) < 1e-3
    assert not df.source.str.startswith("pythia").where(df.block == "Which markers?", False).any()
    assert abs(get("Prospector short-list markers", "mean", "raw") - 0.557) < 1e-3
    assert abs(get("All cells", "kw-patient", "raw") - 0.664) < 1e-3
    assert (df.n_folds == 5).all(), df[df.n_folds != 5]
    # run_feature_selection.py's column-sliced arms must match run_symmetric_saliency.py on all 34 markers
    fs = _csv("feature_selection_results.csv")
    sym = _results()
    sym = sym[sym.source == "raw34d"]
    for arm in ARMS:
        a = fs[(fs.arm == arm) & (fs.cells == "all") & (fs.selection == "all34")].sort_values("fold").auroc.to_numpy()
        b = sym[(sym.arm == arm) & (sym.variant == "all")].sort_values("fold").auroc.to_numpy()
        assert np.allclose(a, b), (arm, a, b)


def compute_km_bayes_ceiling():
    """Exact Kaplan-Meier censoring-induced Bayes-optimal AUROC ceiling on the 254-patient cohort."""
    from statsmodels.duration.survfunc import SurvfuncRight

    lbl = pd.read_csv(CLINICAL_CSV)
    meta = pd.read_pickle(os.path.join(OUT, "optionA_sign", "cell_salience_table.pkl"))
    sids = meta.groupby("sample_id")["label"].first().to_dict()
    df = lbl[lbl["Unique.ID."].isin(sids.keys())].copy()
    df["y"] = df["Unique.ID."].map(sids).astype(int)
    sf = SurvfuncRight(df["survival"].to_numpy(), df["event"].to_numpy())
    t_km, s_km = sf.surv_times, sf.surv_prob
    S = lambda t: float(s_km[np.searchsorted(t_km, t, side="right") - 1]) if t >= t_km[0] else 1.0
    s60 = S(60.0)
    cens = df[(df["y"] == 0) & (df["event"] == 0)]
    m_true_surv = float(np.sum([s60 / S(t) for t in cens["survival"]]))
    n0 = int((df["y"] == 0).sum())
    return 1.0 - m_true_surv / (2.0 * n0), m_true_surv, len(cens), n0


def plot(df, refs, clinical_auc, topo_auc, bayes_ceil):
    """
    Dumbbells, as in run_symmetric_saliency.plot: per row and source, open ring = mean pooling,
    filled dot = per-sample concept centroids, gray dot = concept composition (cohort centroids),
    joined by a line. Missing combinations are simply absent. Fold s.d. is in the CSV, not drawn.
    """
    from matplotlib.lines import Line2D

    labels = [r[1] for r in ROWS]
    blocks = [r[0] for r in ROWS]
    y, pos = 0.0, []  # y positions with a gap between blocks
    for i, b in enumerate(blocks):
        if i and b != blocks[i - 1]:
            y += 0.9
        pos.append(y)
        y += 1
    pos = np.array(pos)
    auc = df.set_index(["row", "arm", "source"]).auroc_mean

    fig, ax = plt.subplots(figsize=(7.2, 7.8), facecolor="white")
    ax.set_facecolor(SURFACE)
    ax.axvspan(bayes_ceil, 0.88, color="#ecece8", zorder=0)
    for j, src in enumerate(SOURCES):
        mk = SOURCES[src][1]
        for i, label in enumerate(labels):
            yy = pos[i] + (j - 1) * 0.27
            vals = [auc.get((label, arm, src), np.nan) for arm in ARMS]
            if np.isnan(vals).all():
                continue
            ax.plot([np.nanmin(vals), np.nanmax(vals)], [yy, yy], color=MUTED, lw=1.2, alpha=0.5, zorder=3)
            for arm, v in zip(ARMS, vals):
                ax.plot(v, yy, mk, color=ARM_FILL[arm], mec=INK, ms=6, mew=1.1, zorder=4)

    # Vertical reference lines
    topo_ls = (0, (6, 1.8, 1.2, 1.8, 1.2, 1.8))
    ax.axvline(0.50, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.axvline(clinical_auc, color="#6e6d68", lw=1.05, ls=(0, (5, 2, 1.2, 2)), zorder=1)
    for x, (txt, ls) in refs.items():
        ax.axvline(x, color=INK, lw=1.05, ls=ls, zorder=1)
    ax.axvline(topo_auc, color="#3d3d3d", lw=1.1, ls=topo_ls, zorder=1)
    ax.axvline(bayes_ceil, color="#333333", lw=1.25, ls="-", zorder=2)

    # Top labels cleanly above the plot frame for clinical, Fig. 7B bridge, and Bayes ceiling
    ax.text(clinical_auc, -1.48, f"Clinical\n({clinical_auc:.2f})", ha="center", va="bottom",
            fontsize=6.4, color="#52514e", clip_on=False)
    ax.text(topo_auc, -1.48, f"Clin. + full topo\n({topo_auc:.2f}, Fig. 7B)", ha="center", va="bottom",
            fontsize=6.4, color="#2f2f2f", clip_on=False)
    ax.text(bayes_ceil, -1.48, f"Bayes ceiling\n({bayes_ceil:.2f})", ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color="#222222", clip_on=False)

    ax.set_xlim(0.48, 0.875)
    ax.set_xticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("AUROC (mean over 5 folds; prospector refit per fold)", fontsize=7.5, color=MUTED)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=7.5, color=INK)
    ax.set_ylim(pos[-1] + 0.6, -1.35)
    for b in dict.fromkeys(blocks):  # block headers
        ax.text(-0.02, pos[blocks.index(b)] - 0.75, b, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=8, fontweight="bold", color=INK)

    # Legend (column-major across 3 columns: 4 items each -> 12/12 slots filled symmetrically)
    col1 = [Line2D([], [], marker=SOURCES[s][1], ls="", color=SURFACE, mec=INK, mew=1.1, ms=6,
                   label=SOURCES[s][0]) for s in SOURCES]
    col1 += [Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 3)), label="Chance (0.50)")]
    col2 = [Line2D([], [], marker="o", ls="", color=ARM_FILL[a], mec=INK, mew=1.1, ms=6, label=ARMS[a])
            for a in ARMS]
    col2 += [Line2D([], [], color="#6e6d68", lw=1.05, ls=(0, (5, 2, 1.2, 2)),
                    label=f"Clinical covariates alone ({clinical_auc:.2f})")]
    col3 = [Line2D([], [], color=INK, lw=1.05, ls=ls, label=f"{t} ({x:.2f})") for x, (t, ls) in refs.items()]
    col3 += [Line2D([], [], color="#3d3d3d", lw=1.1, ls=topo_ls,
                    label=f"Clin. + full topology, Fig. 7B ({topo_auc:.2f})")]
    col3 += [Line2D([], [], color="#333333", lw=1.25, ls="-",
                    label=f"Bayes ceiling, KM censoring ({bayes_ceil:.2f})")]
    handles = col1 + col2 + col3
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.11, 1, 0.955))
    return fig


def main():
    df = collect()
    self_check(df)
    perm = _csv("prospector_evidence_permutation.csv").set_index("statistic").observed_auroc
    val = pd.read_csv(os.path.join(OUT, "optionA_sign", "clinical_stage_validation.csv")).set_index("analysis")
    ldf = pd.read_csv(os.path.join(OUT, "optionA_sign", "clinical_boundary_lasso.csv")).set_index("model")
    clinical_auc = float(val.at["cv5_clinical_only", "value"])
    topo_auc = float(ldf.at["clinical_plus_full_topo_ridge", "auroc_mean"])
    bayes_ceil, m_surv, n_cens, n0 = compute_km_bayes_ceiling()
    print(f"Clinical CV AUROC = {clinical_auc:.4f}; Clin + full topo = {topo_auc:.4f}; KM Bayes ceiling = {bayes_ceil:.4f} "
          f"(expected {m_surv:.2f}/{n_cens} early-censored true >=5y among n0={n0})")
    refs = {round(perm["score-frac"], 3): ("Fraction flagged alone", (0, (3, 2))),
            round(perm["composition"], 3): ("Concept composition alone", (0, (1, 1.5)))}
    df.to_csv(os.path.join(OUT, "fig_verification_summary.csv"), index=False)
    fig = plot(df, refs, clinical_auc, topo_auc, bayes_ceil)
    for out_dir in (OUT, FIG_DIR):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out_dir, f"fig_verification_summary.{ext}"), dpi=300)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
