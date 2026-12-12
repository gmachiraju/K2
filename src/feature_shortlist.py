"""
Feature short-list per salient cell group, from three existing analyses:
  betas    -- Step9 one-vs-rest elasticnet (outputs/fig4_group_coef_heatmap_betas.csv,
              groups x 34 features, MinMax-scaled inputs)
  AIC      -- Step9 AIC-vs-k curves (outputs/aic_concept{g}.obj); k_g = the elbow chosen by
              feature_selection.plot_max_aic_per_k_rescaled_elbowed, the rule used for Step9's plots
  coupling -- Step11 per-sample hexbin Pearson r between Prob_g and each feature, averaged over
              the 254 samples (/oak/stanford/groups/paragm/gautam/outputs/{sample}.mat)
A feature is short-listed for group g if it is among g's top k_g positive betas AND its mean
coupling with Prob_g is > --min-coupling. Also reported: how many of the 5 folds put it in the
fold-clean prospector top 5 (run_feature_selection.py), as an independent check.

Caveats: the Step9 model saw salient labels from all samples (cell-level split), and Prob_g
is a function of the cell's own features, so coupling partly restates the betas in space.
This is a descriptive short-list, not a predictive test.
"""
import argparse
import glob
import os
import sys
from collections import Counter

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")
sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio")

import numpy as np
import pandas as pd

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
COUPLING_DIR = "/oak/stanford/groups/paragm/gautam/outputs"


def elbow_k(aic_results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from feature_selection import aggregate_max_aic_per_k, plot_max_aic_per_k_rescaled_elbowed

    agg = aggregate_max_aic_per_k(aic_results)
    k = plot_max_aic_per_k_rescaled_elbowed(agg)  # draws a figure as a side effect
    plt.close("all")
    return k, agg


def mean_coupling(coupling_dir):
    from utils import deserialize

    mats = [deserialize(p) for p in sorted(glob.glob(os.path.join(coupling_dir, "*.mat")))]
    ref = mats[0]
    stack = np.stack([m.reindex(index=ref.index, columns=ref.columns).to_numpy() for m in mats])
    return pd.DataFrame(np.nanmean(stack, 0), index=ref.index, columns=ref.columns), len(mats)


def assign_tiers(table):
    """Per short-listed feature: 1 = in >=2 groups and fold-clean top-5 in >=4/5 folds;
    2 = in >=2 groups with mean coupling >= 0.5; 3 = in >=2 groups otherwise; 4 = one group."""
    sl = table[table.shortlisted].groupby("feature").agg(
        n_groups=("group", "nunique"), coupling=("coupling", "mean"), votes=("fold_clean_votes", "max"))
    sl["tier"] = np.select([(sl.n_groups >= 2) & (sl.votes >= 4), (sl.n_groups >= 2) & (sl.coupling >= 0.5),
                            sl.n_groups >= 2], [1, 2, 3], 4)
    return sl.sort_values(["tier", "coupling"], ascending=[True, False])


def plot(table, betas, coupling, curves, tiers, path):
    """A: betas, B: coupling (groups x short-listed features, dots = within the group's AIC
    top-k); C: rescaled AIC vs k per group with the elbow marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    import run_verifier_suite as rvs

    groups = sorted(table.group.unique())
    feats = list(tiers.index)
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e1e0d9", "#eb6834"])  # gray midpoint
    in_topk = {(r.group, r.feature): r.shortlisted for r in table.itertuples()}
    B = betas.loc[[f"Group {g}" for g in groups], feats].to_numpy()
    C = coupling.loc[[f"Prob_{g}" for g in groups], feats].to_numpy()

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 4, width_ratios=[3.2, 0.06, 0.32, 1.15], hspace=0.42, wspace=0.05)
    heat_axes = []
    for row, (M, title, lim, label) in enumerate([
            (B, "A  Step9 one-vs-rest betas", np.nanmax(np.abs(B)), "beta"),
            (C, "B  Step11 spatial coupling with group probability", 1.0, "mean hexbin r")]):
        ax = fig.add_subplot(gs[row, 0])
        heat_axes.append(ax)
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i, g in enumerate(groups):
            for j, f in enumerate(feats):
                if (g, f) in in_topk:  # filled = short-listed; ring = in top-k but coupling <= cutoff
                    kept = in_topk[(g, f)]
                    ax.plot(j, i, "o", ms=4.5, mfc=rvs.INK if kept else "none", mec=rvs.INK, mew=1, zorder=3)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([f"group {g}" for g in groups], color=rvs.INK, fontsize=9)
        ax.set_xticks(range(len(feats)))
        ax.set_xticklabels(feats if row else [], rotation=60, ha="right", fontsize=8.5, color=rvs.INK)
        for j, t in enumerate(tiers.tier):  # tier boundaries
            if j and t != tiers.tier.iloc[j - 1]:
                ax.axvline(j - 0.5, color=rvs.INK, lw=1)
        if row:
            for lbl, t in zip(ax.get_xticklabels(), tiers.tier):
                lbl.set_fontweight("bold" if t == 1 else "normal")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left", color=rvs.INK, fontsize=11, pad=18 if row == 0 else 6)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[row, 1]))
        cb.set_label(label, color=rvs.INK, fontsize=9)
    ax = heat_axes[0]
    starts = [0] + [j for j in range(1, len(feats)) if tiers.tier.iloc[j] != tiers.tier.iloc[j - 1]]
    names = {1: "tier 1", 2: "tier 2", 3: "tier 3", 4: "one group"}
    for s, e in zip(starts, starts[1:] + [len(feats)]):
        ax.text((s + e - 1) / 2, -0.6, names[tiers.tier.iloc[s]], ha="center", va="bottom",
                fontsize=9, color=rvs.MUTED)

    ax = fig.add_subplot(gs[:, 3])
    colors = dict(zip(groups, ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e87ba4", "#52514e", "#b08c2a"]))
    for g in groups:
        d = curves[curves.group == g].sort_values("k")
        a = (d.aic - d.aic.min()) / (d.aic.max() - d.aic.min())
        k = table.loc[table.group == g, "aic_k"].iloc[0]
        ax.plot(d.k, a, color=colors[g], lw=2, label=f"group {g} (k={k})")
        ax.plot(k, a[d.k == k].iloc[0], "o", ms=8, color=colors[g], mec="white", mew=1.5, zorder=3)
    ax.set_xlabel("number of top positive-beta features (k)", color=rvs.INK)
    ax.set_ylabel("AIC (rescaled per group)", color=rvs.INK)
    ax.set_title("C  AIC vs k; dots = selected elbow", loc="left", color=rvs.INK, fontsize=11)
    ax.grid(True, color=rvs.GRIDLINE, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(rvs.BASELINE)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Filled dot: short-listed (in the group's AIC-selected top-k positive betas, positive coupling). "
                 "Ring: in top-k, coupling <= 0. Bold: tier 1.", x=0.01, y=0.995, ha="left", fontsize=9,
                 color=rvs.MUTED)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--betas", default=os.path.join(OUT, "fig4_group_coef_heatmap_betas.csv"))
    p.add_argument("--aic-glob", default=os.path.join(OUT, "aic_concept*.obj"))
    p.add_argument("--coupling-dir", default=COUPLING_DIR)
    p.add_argument("--fold-ranking", default=os.path.join(OUT, "feature_selection_results.csv"))
    p.add_argument("--min-coupling", type=float, default=0.0)
    p.add_argument("--output", default=os.path.join(OUT, "feature_shortlist.csv"))
    args = p.parse_args()

    from utils import deserialize

    betas = pd.read_csv(args.betas, index_col=0)
    coupling, n_samples = mean_coupling(args.coupling_dir)
    print(f"coupling: mean over {n_samples} samples, {coupling.shape}")
    fold = pd.read_csv(args.fold_ranking)
    fold = fold[(fold.selection == "prospector") & (fold.cells == "all") & (fold.k == 5)]
    fold_votes = Counter(";".join(fold.features).split(";"))

    rows, curves = [], []
    for path in sorted(glob.glob(args.aic_glob)):
        g = int(os.path.basename(path)[len("aic_concept"):-len(".obj")])
        if g < 0:  # non-salient estimator: no betas row in the Fig 4 matrix
            continue
        k, agg = elbow_k(deserialize(path))
        curves += [{"group": g, **r} for r in agg]
        b = betas.loc[f"Group {g}"]
        top = b[b > 0].sort_values(ascending=False).head(k)
        for rank, (feat, beta) in enumerate(top.items(), 1):
            c = coupling.loc[f"Prob_{g}", feat]
            rows.append({"group": g, "aic_k": k, "beta_rank": rank, "feature": feat, "beta": beta,
                         "coupling": c, "shortlisted": c > args.min_coupling,
                         "fold_clean_votes": fold_votes.get(feat, 0)})
    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    pd.DataFrame(curves).to_csv(args.output.replace(".csv", "_aic_curves.csv"), index=False)

    print(table.round(2).to_string(index=False))
    sl = table[table.shortlisted]
    print("\nshort-list by group:")
    for g, d in sl.groupby("group"):
        print(f"  group {g} (k={d.aic_k.iloc[0]}): {', '.join(d.feature)}")
    tiers = assign_tiers(table)
    tiers.to_csv(args.output.replace(".csv", "_tiers.csv"))
    print("\ntiers:\n" + tiers.round(2).to_string())
    png = args.output.replace(".csv", ".png")
    plot(table, betas, coupling, pd.DataFrame(curves), tiers, png)
    print(f"saved {args.output} (+ _tiers.csv, _aic_curves.csv, {os.path.basename(png)})")


if __name__ == "__main__":
    main()
