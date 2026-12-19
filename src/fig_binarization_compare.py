"""
Side-by-side comparison of per-sample Otsu thresholding vs. symmetric score > 0 binarization
for the selected prospector (model 41: K=12, r=5, alpha=1e10, tau=1), evaluated with each biopsy's
held-out fold-refit kernel (5-fold sample-level CV, seed 42).

Shows a class-1 mortality biopsy (S87, paper example) and a representative class-0 survival biopsy
(S46, close to the class-0 cohort mean under both rules):
  Col 1: Raw held-out prospect score s(v) (diverging colormap centered at 0)
  Col 2: Per-sample min-max + Otsu binarization (forces high flagging in class-0 biopsy)
  Col 3: Symmetric score > 0 binarization (cleanly separates class-1 vs class-0 biopsy)
  Col 4: score > 0 cells colored by cell group (only mortality-active groups 0, 2, 4, 5, 6, 7)

Writes docs/Springer_Nature_LaTeX_Template/figures/figS_binarization_compare.{pdf,png}.

Usage:
  python src/fig_binarization_compare.py
"""
import os
import pickle
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from sklearn.model_selection import StratifiedKFold


def threshold_otsu(arr, nbins=256):
    """Exact 256-bin Otsu threshold (identical to skimage.filters.threshold_otsu, zero skimage import)."""
    hist, bin_edges = np.histogram(arr, bins=nbins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * bin_centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(bin_centers[int(np.argmax(var_between))])

import fig_common as fc
import prospect_population as pp
import run_verifier_suite as rvs

SAMPLES = [
    (87, "Class 1 (≥5-yr survival): S87"),
    (46, "Class 0 (<5-yr survival): S46"),
]
COUNTS_PKL = os.path.join(fc.OUT, "prospect_neighbor_counts.pkl")
OUT_BASE = os.path.join(fc.FIG_DIR, "figS_binarization_compare")


def load_graph(sid):
    for pat in (f"S{sid}_joint_concept.obj", f"S{sid}.obj"):
        p = os.path.join(fc.GRAPHS_DIR, pat)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
    raise FileNotFoundError(f"Graph for S{sid} not found in {fc.GRAPHS_DIR}")


def draw_tissue(ax, G, nodes, cvals, title, cmap=None, norm=None, edges=True):
    xy = np.array([G.nodes[n]["center_coord"] for n in nodes])
    if edges:
        segs = [(G.nodes[i]["center_coord"], G.nodes[j]["center_coord"]) for i, j in G.edges]
        ax.add_collection(LineCollection(segs, colors=(0.55, 0.55, 0.55, 0.14), linewidths=0.06, zorder=1))
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=2.6, c=cvals, cmap=cmap, norm=norm, linewidths=0, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9.5, pad=4)
    return sc


def main():
    with open(rvs.DEFAULT_LABEL_DICT, "rb") as f:
        label_dict = pickle.load(f)
    counts = pd.read_pickle(COUNTS_PKL)
    sprites = pp.sprite_vectors(counts)
    sids_all = np.array(sorted(sprites.keys()))
    X_spr = np.stack([sprites[s] for s in sids_all])
    y_spr = np.array([int(label_dict[s]) for s in sids_all], dtype=int)

    # Fit held-out fold kernel for each target sample (StratifiedKFold 5, seed 42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_B = {}
    for tr_i, te_i in skf.split(sids_all, y_spr):
        B_f = pp.fit_inferential_kernel(X_spr[tr_i], y_spr[tr_i], 1e10, 1.0)
        for s in sids_all[te_i]:
            fold_B[int(s)] = B_f

    fig, axes = plt.subplots(len(SAMPLES), 4, figsize=(14.0, 7.0), facecolor="white")
    fig.subplots_adjust(wspace=0.06, hspace=0.18, right=0.91)
    norm = TwoSlopeNorm(vmin=-120.0, vcenter=0.0, vmax=120.0)
    sc_ref = None
    active_groups = set()

    for r_idx, (sid, row_title) in enumerate(SAMPLES):
        G = load_graph(sid)
        nodes = sorted(G.nodes)
        sub = counts[counts["sample_id"] == sid].set_index("node").reindex(nodes)
        scores = pp.cell_scores(sub.reset_index(), fold_B[sid])
        grp = sub["concept"].to_numpy()

        # Per-sample min-max + Otsu
        lo, hi = scores.min(), scores.max()
        s_mm = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        m_otsu = s_mm > threshold_otsu(s_mm) if hi > lo else np.zeros(len(scores), dtype=bool)
        m_sign = scores > 0
        active_groups.update(np.unique(grp[m_sign]).tolist())

        print(f"S{sid} (y={label_dict[sid]}): mean_score={scores.mean():.1f}, "
              f"otsu={m_otsu.mean():.1%}, sign={m_sign.mean():.1%}, "
              f"sign_groups={sorted(np.unique(grp[m_sign]).tolist())}")

        # Col 0: Raw held-out score
        ax0 = axes[r_idx, 0]
        sc_ref = draw_tissue(
            ax0, G, nodes, np.clip(scores, -120, 120),
            f"Raw prospect score\n(mean {scores.mean():+.1f})",
            cmap=fc.OUTCOME_CMAP, norm=norm,
        )
        ax0.text(-0.08, 0.5, row_title, transform=ax0.transAxes, rotation=90,
                 va="center", ha="center", fontsize=10.5, fontweight="bold")

        # Col 1: Per-sample Otsu
        ax1 = axes[r_idx, 1]
        draw_tissue(
            ax1, G, nodes, np.where(m_otsu, fc.SALIENCE_COLORS[1], fc.SALIENCE_COLORS[0]),
            f"Per-sample Otsu\n({m_otsu.mean():.1%} flagged)",
        )

        # Col 2: score > 0
        ax2 = axes[r_idx, 2]
        draw_tissue(
            ax2, G, nodes, np.where(m_sign, fc.SALIENCE_COLORS[1], fc.SALIENCE_COLORS[0]),
            f"Symmetric score > 0\n({m_sign.mean():.1%} flagged)",
        )

        # Col 3: score > 0 colored by cell group
        ax3 = axes[r_idx, 3]
        g_cols = [fc.GROUP_COLORS[int(g)] if flag else "lightgray" for g, flag in zip(grp, m_sign)]
        draw_tissue(
            ax3, G, nodes, g_cols,
            f"score > 0 by cell group\n({len(np.unique(grp[m_sign]))} active groups)",
        )

    # Colorbar for Col 0
    cax = fig.add_axes([0.925, 0.54, 0.012, 0.32])
    cb = fig.colorbar(sc_ref, cax=cax)
    cb.set_label("Held-out prospect score\n(+ survival / − mortality; ±120)", fontsize=8.3)
    cb.ax.tick_params(labelsize=8)

    # Legend for active groups in Col 3
    handles = [
        Line2D([], [], marker="o", ls="", color=fc.GROUP_COLORS[g], ms=6.5, label=f"Group {g}")
        for g in sorted(active_groups)
    ] + [Line2D([], [], marker="o", ls="", color="lightgray", ms=6.5, label="score ≤ 0")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.915, 0.28),
               frameon=False, fontsize=8.2, title="Active groups", title_fontsize=8.5)

    for ext in ("pdf", "png"):
        out = f"{OUT_BASE}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
