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


def plot(df, refs):
    """
    Dumbbells, as in run_symmetric_saliency.plot: per row and source, open ring = mean pooling,
    filled dot = per-sample concept centroids, diamond = concept composition (cohort centroids),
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

    fig, ax = plt.subplots(figsize=(6.4, 7.6), facecolor="white")
    ax.set_facecolor(SURFACE)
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
    for x, (txt, ls) in refs.items():
        ax.axvline(x, color=INK, lw=1, ls=ls, zorder=1)
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0.48, 0.74)
    ax.set_xticks([0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("AUROC (mean over 5 folds; prospector refit per fold)", fontsize=7.5, color=MUTED)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=7.5, color=INK)
    ax.set_ylim(pos[-1] + 0.6, -1.2)
    for b in dict.fromkeys(blocks):  # block headers
        ax.text(-0.02, pos[blocks.index(b)] - 0.75, b, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=8, fontweight="bold", color=INK)
    # legend fills column-major: (sources) (pooling) (reference lines + chance)
    handles = [Line2D([], [], marker=SOURCES[s][1], ls="", color=SURFACE, mec=INK, mew=1.1, ms=6,
                      label=SOURCES[s][0]) for s in SOURCES]
    handles += [Line2D([], [], marker="o", ls="", color=ARM_FILL[a], mec=INK, mew=1.1, ms=6, label=ARMS[a])
                for a in ARMS]
    handles += [Line2D([], [], color=INK, lw=1, ls=ls, label=f"{t} ({x:.2f})") for x, (t, ls) in refs.items()]
    handles += [Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="Chance (0.50)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def main():
    df = collect()
    self_check(df)
    perm = _csv("prospector_evidence_permutation.csv").set_index("statistic").observed_auroc
    refs = {round(perm["score-frac"], 3): ("Fraction flagged alone", (0, (3, 2))),
            round(perm["composition"], 3): ("Concept composition alone", (0, (1, 1.5)))}
    df.to_csv(os.path.join(OUT, "fig_verification_summary.csv"), index=False)
    fig = plot(df, refs)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_verification_summary.{ext}"), dpi=300)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
