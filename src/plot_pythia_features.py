"""
Figure for Results 3.7 (Pythia-160m read through the prospector's cell groups), clean embeddings (mean over gene
words; WORKLOG_2026-11-29), sentence formats A and B. Reads outputs only:
  pythia_interp_clean-<tag>/pythia_interp_probes.csv         held-out probes (pythia_interpretability.py), A and B
  token_sae_<run>_latents.csv, cell_sae_<run>_latents.csv    held-out latent x group AUROC and x marker r, atlas
                                                             labels (token_sae_features.py); panel C
  pythia_interp_clean-nophospho-zpos/pythia_interp_corr_concepts.csv   B dims x group Pearson r; panel D
Writes outputs/fig_pythia_features.{png,pdf}. The old-pooling figure (1,024-latent SAE) is in git history.

Usage: python src/plot_pythia_features.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks", "spatial-bio", "outputs")
FMT_DIRS = {"pythia-A": "pythia_interp_clean-nophospho", "pythia-B": "pythia_interp_clean-nophospho-zpos"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f4f2", "#c9c9c6", "#8e8e8a", "#4f4f4c", "#1c1c1b"])  # grayscale: group colors are reserved for cell groups
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e1e0d9", "#eb6834"])  # as prospector_evidence.py
PROBE_ROWS = [("raw34d", "Raw markers (34)"), ("pythia-A", "Pythia, format A"), ("pythia-B", "Pythia, format B"),
              ("encoder", "Encoder (groups built on it)"), ("concept-only", "Cell group identity only")]
REFERENCE = {"encoder", "concept-only"}
# Panel C: (block, SAE file stem, latent, marker profile, (marker, sign) self-check, atlas label). Latents are each
# group's best shared context latent by training AUROC (token_sae_groups.py, outputs/token_sae_groups.csv); atlas
# label = top LuCA cell types by enrichment. *: the label follows the gene word the token latent reads (E-cadherin).
BLOCKS = {"A": "Token SAE, format A", "B": "Token SAE, format B", "C": "Cell SAE, format A"}
LATENTS = [
    ("A", "token_sae_8192_panel_nophospho", 1090, "E-cad / pan-keratin high", ("ECAD", 1), "multiciliated, lung epithelial"),
    ("A", "token_sae_8192_panel_nophospho", 4945, "pan-keratin / E-cad high", ("PANKERATIN", 1), "mesothelial, malignant"),
    ("A", "token_sae_8192_panel_nophospho", 6373, "E-cad low", ("ECAD", -1), "non-classical monocyte, pericyte"),
    ("A", "token_sae_8192_panel_nophospho", 2403, "E-cad low", ("ECAD", -1), "multiciliated, lung epithelial*"),
    ("B", "token_sae_8192_panel_nophospho-zpos", 3807, "pan-keratin / E-cad high", ("PANKERATIN", 1), "mesothelial, AT1"),
    ("B", "token_sae_8192_panel_nophospho-zpos", 3394, "p21", ("P21", 1), "dendritic, CD1c+ myeloid DC"),
    ("B", "token_sae_8192_panel_nophospho-zpos", 4603, "ERK / pERK1/2", ("ERK1_2_PT202_PY204", 1), "NK, mast"),
    ("B", "token_sae_8192_panel_nophospho-zpos", 6945, "PTEN", ("PTEN", 1), "stromal, pericyte"),
    ("B", "token_sae_8192_panel_nophospho-zpos", 6982, "p4EBP1", ("P4EBP1", 1), "stromal, myeloid"),
    ("C", "cell_sae_8192_cellatlasA_nophospho", 7985, "E-cad / pan-keratin high", ("ECAD", 1), "multiciliated, AT1"),
    ("C", "cell_sae_8192_cellatlasA_nophospho", 4689, "E-cad low", ("ECAD", -1), "neutrophil, non-classical monocyte"),
    ("C", "cell_sae_8192_cellatlasA_nophospho", 3272, "E-cad low", ("ECAD", -1), "non-classical monocyte, cDC"),
]
DIM_MIN_R = 0.12  # panel D: dims whose largest |r| with any cell group reaches this
MARKERS = ["BETA_CATENIN", "AKT", "EGFR", "P21", "PTEN", "ERK", "ERK1_2_PT202_PY204", "CK7", "PGSK3BETA",
           "ECAD", "PANKERATIN", "NAKATPASE", "P4EBP1", "CA9"]
LABEL = {"BETA_CATENIN": "β-catenin", "CYCLIN_B": "Cyclin B", "P21": "p21", "ECCENTRICITY": "Eccentricity",
         "STAT3_PY705": "pSTAT3 Y705", "ECAD": "E-cadherin", "PANKERATIN": "Pan-keratin",
         "NAKATPASE": "Na/K-ATPase", "P4EBP1": "p4EBP1", "PGSK3BETA": "pGSK3β", "ERK1_2_PT202_PY204": "pERK1/2"}


def probe_table():
    """Fold mean / s.d. per source; Pythia from each format's run, references (identical in both) from B's."""
    ps = []
    for name, d in FMT_DIRS.items():
        p = pd.read_csv(os.path.join(OUT, d, "pythia_interp_probes.csv"))
        p["source"] = p["source"].replace({"pythia": name})
        ps.append(p if name == "pythia-B" else p[p.source == name])
    return pd.concat(ps).groupby("source").agg(["mean", "std"]).drop(columns="fold", level=0)


def _dots(ax, t, metric, chance, xlabel):
    rows = [(k, lab) for k, lab in PROBE_ROWS if not np.isnan(t.loc[k, (metric, "mean")])]
    for i, (k, lab) in enumerate(rows):
        m, sd = t.loc[k, (metric, "mean")], t.loc[k, (metric, "std")]
        c = MUTED if k in REFERENCE else INK
        ax.errorbar(m, i, xerr=sd, fmt="o", color=c, mfc=SURFACE if k in REFERENCE else c, mec=c, ms=6,
                    elinewidth=1, capsize=0)
        ax.annotate(f"{m:.2f}", (m, i), xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=6.5, color=MUTED)
    ax.axvline(chance, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows], fontsize=7, color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.set_xlabel(xlabel, fontsize=7, color=MUTED)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    t = probe_table()
    picks = pd.read_csv(os.path.join(OUT, "token_sae_groups.csv"))
    picks = picks[picks.pool == "shared"]
    rows = []
    for blk, stem, l, prof, (mk, sign), atlas in LATENTS:
        x = pd.read_csv(os.path.join(OUT, f"{stem}_latents.csv")).set_index("latent").loc[l]
        run = stem.split("_sae_", 1)[1]
        # self-checks: each latent is some group's pick, its marker profile is the labelled one, and it is shared
        assert l in set(picks[picks.run == run].latent), (stem, l)
        top = x[[f"r_{m}" for m in MARKERS]].abs().idxmax()[2:]
        assert np.sign(x[f"r_{mk}"]) == sign and (top == mk or abs(x[f"r_{mk}"]) > 0.3), (stem, l, top)
        assert x.origin == "shared", (stem, l)
        rows.append((blk, f"{l} · {prof} · {atlas}", [x[f"auroc_g{g}"] for g in range(12)],
                     [x[f"r_{m}"] for m in MARKERS]))
    labels = [r_[1] for r_ in rows]
    A, R = np.array([r_[2] for r_ in rows]), np.array([r_[3] for r_ in rows])
    blocks = [r_[0] for r_ in rows]

    fig = plt.figure(figsize=(7.2, 9.0), facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.75, 1.75, 0.8], width_ratios=[1, 1], hspace=0.55, wspace=0.75)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    _dots(axA, t, "concept_bal_acc", 1 / 12, "Cell group probe: balanced accuracy\n(12 groups; held-out samples)")
    axA.set_xlim(0, 1.02)
    _dots(axB, t, "flagged_auroc", 0.5, "Flagged-cell probe: AUROC\n(held-out samples)")
    axB.set_xlim(0.45, 1.0)

    sub = gs[1, :].subgridspec(1, 2, width_ratios=[12, len(MARKERS)], wspace=0.06)
    axC, axD = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    imC = axC.imshow(A, cmap=SEQ, vmin=0.5, vmax=0.9, aspect="auto")
    lim = 0.9
    imD = axD.imshow(R, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    axC.set_xticks(range(12))
    axC.set_xticklabels([str(c) for c in range(12)], fontsize=7, color=INK)
    axC.set_xlabel("Cell group", fontsize=7, color=MUTED)
    axC.set_yticks(range(len(labels)))
    axC.set_yticklabels(labels, fontsize=6, color=INK)
    for i in range(1, len(blocks)):  # block separators and names
        if blocks[i] != blocks[i - 1]:
            for ax in (axC, axD):
                ax.axhline(i - 0.5, color="white", lw=2.5)
    for b in BLOCKS:
        i0 = blocks.index(b)
        axD.text(len(MARKERS) - 0.3, i0 - 0.5 + blocks.count(b) / 2, BLOCKS[b].replace(", ", ",\n"), va="center",
                 ha="left", fontsize=6.5, color=MUTED)
    axD.set_xticks(range(len(MARKERS)))
    axD.set_xticklabels([LABEL.get(m, m) for m in MARKERS], rotation=60, ha="right", fontsize=6.5, color=INK)
    axD.set_yticks([])
    for ax in (axC, axD):
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    for i in range(len(labels)):  # annotate the best cell group per latent
        j = A[i].argmax()
        axC.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                 color="white" if A[i, j] > 0.75 else INK)
    cb1 = fig.colorbar(imC, ax=axC, orientation="horizontal", fraction=0.05, pad=0.28)
    cb1.set_label("Latent AUROC for the cell group (held-out)", fontsize=6.5, color=MUTED)
    cb2 = fig.colorbar(imD, ax=axD, orientation="horizontal", fraction=0.05, pad=0.28)
    cb2.set_label("Pearson r of latent with marker (held-out)", fontsize=6.5, color=MUTED)
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6, colors=MUTED, length=0)
        cb.outline.set_visible(False)
    # D: Pythia dims x cell groups, dims ordered by hierarchical clustering of their r profiles ("feature blocks")
    from scipy.cluster.hierarchy import leaves_list, linkage

    rd = pd.read_csv(os.path.join(OUT, FMT_DIRS["pythia-B"], "pythia_interp_corr_concepts.csv"), index_col=0)
    keep = rd[rd.abs().max(axis=1) >= DIM_MIN_R]
    order = leaves_list(linkage(keep.to_numpy(), "average", metric="correlation"))
    axE = fig.add_subplot(gs[2, :])
    imE = axE.imshow(keep.to_numpy()[order].T, cmap=DIV, vmin=-0.3, vmax=0.3, aspect="auto", interpolation="nearest")
    axE.set_yticks(range(12))
    axE.set_yticklabels([str(c) for c in range(12)], fontsize=6.5, color=INK)
    axE.set_ylabel("Cell group", fontsize=7, color=MUTED)
    axE.set_xticks([])
    axE.set_xlabel(f"Pythia-160m (format B) embedding dimensions with |r| ≥ {DIM_MIN_R} for some cell group "
                   f"({len(keep)} of {len(rd)}), ordered by clustering", fontsize=7, color=MUTED)
    for s_ in axE.spines.values():
        s_.set_visible(False)
    axE.tick_params(length=0)
    cb3 = fig.colorbar(imE, ax=axE, orientation="vertical", fraction=0.02, pad=0.01)
    cb3.set_label("Pearson r", fontsize=6.5, color=MUTED)
    cb3.ax.tick_params(labelsize=6, colors=MUTED, length=0)
    cb3.outline.set_visible(False)
    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C"), (axE, "D")):
        ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, ha="right")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_pythia_features.{ext}"), dpi=300, bbox_inches="tight")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
