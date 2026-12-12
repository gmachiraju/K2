"""
Is there class signal *inside* a prospector concept, in label-free cell representations?

The prospector attributes the class difference to tissue composition: which concepts are
present and which sit together (concept/pair shares alone: AUROC ~0.71). This asks the
complementary question with the transcriptomic suite, using the prospector's concepts as
given: for each concept c, each sample is represented by the mean embedding of its concept-c
cells, and the same elasticnet / folds as everywhere else (StratifiedKFold(5, shuffle,
random_state=42) over all samples sorted by id) predicts its class. Samples with fewer than
--min-cells concept-c cells sit out that concept (dropped from both train and test).

Near-chance within-concept AUROC (with composition at ~0.71) supports the prospector's
reading that classes differ in which cells are present rather than how they look; a concept
with real within-concept signal is cell-state signal the composition kernel can't see.

One --source per run (array tasks); --plot-only combines the per-source CSVs into a chart.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import run_symmetric_saliency as rss
import run_verifier_suite as rvs

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
N_CONCEPTS = 12


def concept_means(values, obs, n_concepts=N_CONCEPTS):
    """(sample_ids, means (n_samples, n_concepts, d), cell counts (n_samples, n_concepts))."""
    from scipy.sparse import csr_matrix

    sids, s_idx = np.unique(np.asarray(obs["sample_id"]), return_inverse=True)
    group = s_idx * n_concepts + np.asarray(obs["concept"]).astype(int)
    n_groups = len(sids) * n_concepts
    ind = csr_matrix((np.ones(len(group)), (group, np.arange(len(group)))), shape=(n_groups, len(group)))
    sums = np.asarray(ind @ values)
    n = np.bincount(group, minlength=n_groups)
    means = sums / np.maximum(n, 1)[:, None]
    return list(sids), means.reshape(len(sids), n_concepts, -1), n.reshape(len(sids), n_concepts)


def run_source(args):
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    import verifier_features as vf
    from train_verifiers import build_verifier_zoo
    from utils import deserialize

    label_dict = deserialize(args.label_dict)
    graphs_dir, attr = rss.SOURCES[args.source]
    print(f"loading {args.source} ({graphs_dir} :: {attr})")
    values, obs = vf.load_node_attr(graphs_dir, attr)
    # C2S-Scale/Gemma graph copies carry no 'concept' attr: take it from the counts cache (sprite
    # concepts, checked equal to the c2s_graphs attr), row-aligned like run_symmetric_saliency.
    counts = pd.read_pickle(args.counts_cache).set_index(["sample_id", "node"])["concept"]
    obs = obs.assign(concept=counts.loc[pd.MultiIndex.from_frame(obs[["sample_id", "node"]])].to_numpy())
    print(f"  {values.shape}")
    sids, means, n = concept_means(values, obs)
    # Self-check: one (sample, concept) mean against a direct computation.
    c = int(np.argmax(n[0]))
    rows = (obs["sample_id"] == sids[0]).to_numpy() & (obs["concept"] == c).to_numpy()
    assert n[0, c] == rows.sum() and np.allclose(means[0, c], values[rows].astype(np.float64).mean(axis=0)), "concept means wrong"
    del values
    y = np.array([label_dict[s] for s in sids])

    clf = build_verifier_zoo()["elasticnet"]
    skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)
    out = []
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        for c in range(N_CONCEPTS):
            ok = n[:, c] >= args.min_cells
            tr_c, te_c = tr[ok[tr]], te[ok[te]]
            row = {"source": args.source, "concept": c, "fold": fold, "n_train": len(tr_c), "n_test": len(te_c),
                   "n_test_c1": int(y[te_c].sum()), "auroc": np.nan, "auprc": np.nan}
            if len(set(y[tr_c])) == 2 and len(set(y[te_c])) == 2:
                p = clone(clf).fit(means[tr_c, c], y[tr_c]).predict_proba(means[te_c, c])[:, 1]
                row.update(auroc=roc_auc_score(y[te_c], p), auprc=average_precision_score(y[te_c], p))
            out.append(row)
            print(f"  fold {fold} concept {c:2d} (n_test {len(te_c):3d}): AUROC {row['auroc']:.3f}", flush=True)
    tag = args.source.replace(":", "_")
    pd.DataFrame(out).to_csv(os.path.join(args.output_dir, f"within_concept_{tag}.csv"), index=False)
    print(f"saved {args.output_dir}/within_concept_{tag}.csv")


# --- chart ---------------------------------------------------------------------
def plot(results, metric, output_path, composition, sprite_weights, cv):
    """One row per concept (sorted by sprite weight); one dot per source; reference lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    S, INK, MUTED = rvs.SURFACE, rvs.INK, rvs.MUTED
    sources = [s for s in rss.SOURCES if s in set(results["source"])]
    colors = dict(zip(rss.SOURCES, rvs.SOURCE_COLORS))
    mean = results.groupby(["concept", "source"])[metric].mean()
    concepts = sorted(sprite_weights, key=lambda c: -sprite_weights[c])

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(concepts) + 2.2))
    ax.set_facecolor(S)
    ax.grid(True, axis="x", color=rvs.GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(rvs.BASELINE)
    ax.tick_params(colors=MUTED)
    offsets = np.linspace(-0.25, 0.25, len(sources)) if len(sources) > 1 else [0.0]
    for i, c in enumerate(concepts):
        for off, src in zip(offsets, sources):
            ax.plot(mean.get((c, src), np.nan), i + off, "o", color=colors[src], mec=S, ms=7, mew=1.5, zorder=4)
    chance = 0.5 if metric == "auroc" else composition["prevalence"]
    ax.axvline(chance, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.axvline(composition[metric], color=INK, linewidth=1.2)
    ax.set_yticks(np.arange(len(concepts)))
    n_test = results.groupby("concept")["n_test"].mean()  # held-out samples per fold with >= min-cells
    ax.set_yticklabels([f"concept {c}  (kernel weight {sprite_weights[c]:+.1f}; n={n_test[c]:.0f}/fold)"
                        for c in concepts], color=INK)
    ax.set_ylim(len(concepts) - 0.5, -0.5)
    lo = min(0.3, np.floor(min(mean.min(), chance) * 20) / 20 - 0.02)
    ax.set_xlim(lo, 1.0)
    title = metric.upper()
    ax.set_xlabel(f"{title} (mean, {cv}-fold CV), from the mean embedding of each concept's cells", color=INK)
    ax.set_title(f"Class signal within prospector concepts: {title}", color=INK, loc="left")
    handles = [Line2D([], [], marker="o", ls="", color=colors[s], mec=S, ms=7, label=s) for s in sources]
    handles += [Line2D([], [], color=INK, lw=1.2, label=f"prospector composition only ({composition[metric]:.2f})"),
                Line2D([], [], color=MUTED, ls=(0, (4, 3)), label=f"chance ({chance:.2f})")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.8 / fig.get_figheight(), 1, 1))
    fig.savefig(output_path, dpi=200, facecolor="white")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=list(rss.SOURCES))
    p.add_argument("--source-index", type=int, default=None, help="index into run_symmetric_saliency.SOURCES")
    p.add_argument("--label-dict", default=rvs.DEFAULT_LABEL_DICT)
    p.add_argument("--counts-cache", default=os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl"))
    p.add_argument("--min-cells", type=int, default=10)
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--output-dir", default=OUT_DIR)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    if args.plot_only:
        paths = [os.path.join(args.output_dir, f"within_concept_{s.replace(':', '_')}.csv") for s in rss.SOURCES]
        results = pd.concat([pd.read_csv(f) for f in paths if os.path.exists(f)], ignore_index=True)
        composition = rss.composition_baseline(args.label_dict, args.cv)
        import verifier_features as vf

        sw = vf.load_sprite_weights(rvs.DEFAULT_K2MODEL_PATH)  # saved kernel; only orders/labels rows
        for metric in ("auroc", "auprc"):
            out = os.path.join(args.output_dir, f"within_concept_{metric}.png")
            plot(results, metric, out, composition, sw, args.cv)
            print(f"saved {out}")
        return
    if args.source_index is not None:
        args.source = list(rss.SOURCES)[args.source_index]
    run_source(args)


if __name__ == "__main__":
    main()
