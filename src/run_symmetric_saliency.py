"""
Symmetric, fold-clean test of the prospector as a cell filter.

run_verifier_suite.py's label-aware arms filter class-1 samples only (class 0 keeps all
cells), so a held-out sample's input depends on its own label, and the prospector kernel was
fit on all 254 samples. Here, inside each CV fold:
  1. the inferential kernel is refit on the training samples only (prospect_population helpers,
     checked to reproduce the saved kernel when fit on everything),
  2. every cell of every sample (both classes) is scored with that kernel,
  3. cells scoring > 0 (the kernel's class-1-leaning side) are kept, in every sample,
so the same rule, blind to the test labels, picks the cells in both classes.

Variants (cell filter for every sample; samples with nothing flagged fall back to all cells):
  all              -- no filter
  prospector       -- fold kernel, score > 0
  prospector-otsu  -- fold kernel, pooled Otsu cutoff from training cells (keeps ~95%: weak)
  prospector-local -- fold kernel, original per-sample min-max + Otsu rule
  null-random      -- per sample, random cells, same count as `prospector` flags (--n-seeds)
  null-concept     -- per sample, random cells with `prospector`'s per-concept counts (--n-seeds)
Arms: mean pool, max pool, kernel-weighted cohort concept centroids (fold kernel's sprite weights),
and kw-patient: the same kernel weighting over each sample's OWN per-concept centroids. kw-cohort uses
centroids shared by all samples, so a sample enters only through its concept frequencies (the same
12 numbers for every source); kw-patient is the arm that uses each sample's expression.
Folds match run_verifier_suite.run_cv_eval (StratifiedKFold(5, shuffle, random_state=42)
over samples sorted by id). Samples are the CV unit, not patients.

One --source per run (array tasks); --plot-only combines the per-source CSVs into charts.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import prospect_population as pp
import run_verifier_suite as rvs

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
SOURCES = {  # name -> (graphs_dir, node attr)
    "raw34d": (rvs.DEFAULT_GRAPHS_DIR, "raw"),
    "emb512d": (rvs.DEFAULT_GRAPHS_DIR, "emb"),
    "c2s:pythia-160m": (rvs.DEFAULT_GRAPHS_DIR, "c2s_emb"),
    "c2s:c2s-scale-1b": ("/oak/stanford/groups/paragm/gautam/c2s_embs/c2s-scale-1b", "c2s_emb"),
    "c2s:c2s-gemma-2b": ("/oak/stanford/groups/paragm/gautam/c2s_embs/c2s-gemma-2b", "c2s_emb"),
}
# Input filtering: Pythia-160m on sentences of 10 markers (outputs/c2s_input_filter_sets.json),
# the feature short-list vs 3 random sets. Indices 5-8 for --source-index. Charts use SOURCES only.
INPUT_FILTER_SOURCES = {
    f"c2s:pythia-160m-{s}": (f"/oak/stanford/groups/paragm/gautam/c2s_embs/pythia-160m-{s}", "c2s_emb")
    for s in ["shortlist", "rand0", "rand1", "rand2"]
}
# Concatenated per-cell features (index 9). The "combined:" prefix keeps --plot-only's glob from matching it.
COMBINED_SOURCES = {"combined:raw34d+pythia-160m": ["raw34d", "c2s:pythia-160m"]}
# Fixed Pythia inputs (WORKLOG 2026-10-29): A = phosphosite tokens dropped, B = A + above-cohort-mean markers
# only. Indices 10-11.
REEMBED_SOURCES = {
    f"c2s:pythia-160m-{s}": (f"/oak/stanford/groups/paragm/gautam/c2s_embs/pythia-160m-{s}", "c2s_emb")
    for s in ["nophospho", "nophospho-zpos"]
}
ALL_SOURCES = {**SOURCES, **INPUT_FILTER_SOURCES, **{k: None for k in COMBINED_SOURCES}, **REEMBED_SOURCES}
# Raw + variant B (the paper's Pythia from 2026-10-30), index 12; added last to keep earlier indices fixed
COMBINED_SOURCES["combined:raw34d+pythia-160m-nophospho-zpos"] = ["raw34d", "c2s:pythia-160m-nophospho-zpos"]
ALL_SOURCES["combined:raw34d+pythia-160m-nophospho-zpos"] = None
# Input filtering redone B-style (phosphosites dropped: short-list 9 markers, rand2 8), indices 13-16
ALL_SOURCES.update({
    f"c2s:pythia-160m-nophospho-zpos-{s}": (f"/oak/stanford/groups/paragm/gautam/c2s_embs/pythia-160m-nophospho-zpos-{s}", "c2s_emb")
    for s in ["shortlist", "rand0", "rand1", "rand2"]
})
# Clean, batch-independent Pythia cell embeddings (TODO 21/22c; pythia_token_sae.py embed: last layer, mean over the
# cell's gene words, masked): 17 A, 18 raw+A, 19 B, 20 raw+B; added last to keep earlier indices fixed.
for _s in ["nophospho", "nophospho-zpos"]:
    ALL_SOURCES[f"c2s:pythia-160m-clean-{_s}"] = (f"/oak/stanford/groups/paragm/gautam/c2s_embs/pythia_cell_L12_ours_{_s}.npz", None)
    COMBINED_SOURCES[f"combined:raw34d+pythia-160m-clean-{_s}"] = ["raw34d", f"c2s:pythia-160m-clean-{_s}"]
    ALL_SOURCES[f"combined:raw34d+pythia-160m-clean-{_s}"] = None
ARMS = {"mean": "mean pool", "max": "max pool", "kw-cohort": "prospector-concept centroids",
        "kw-patient": "prospector-concept centroids, per sample"}


def fold_variants(counts, scores, train_cells, n_seeds):
    """{(variant, seed): is_salient column} for one fold's kernel scores."""
    from skimage.filters import threshold_otsu

    obs = counts[["sample_id", "node", "concept"]]
    flagged = scores > 0  # kernel is log2fc-based: positive = leans class 1; no cutoff to fit
    out = {("all", None): np.zeros(len(obs), dtype=bool),
           ("prospector", None): flagged,
           # pooled Otsu splits off the long negative tail (concepts 8/10), keeping ~95% of cells
           ("prospector-otsu", None): scores > threshold_otsu(scores[train_cells]),
           ("prospector-local", None): pp.per_sample_otsu(scores, obs["sample_id"])}
    ref = obs.assign(is_salient=flagged)
    by_concept = ref.assign(sample_id=ref["sample_id"].astype(str) + "|" + ref["concept"].astype(str))
    for seed in range(n_seeds):
        noise = np.random.default_rng(seed).random(len(obs))
        out[("null-random", seed)] = rvs.matched_subset_column(ref, noise)
        out[("null-concept", seed)] = rvs.matched_subset_column(by_concept, noise)
    return out


def hypothesis_variants(scores, lambdas):
    """
    --hypothesis-tests: is the class signal how much salient tissue a sample has, which the
    filter throws away? (docs/WORKLOG_2026-10-28...). "+frac" variants append the sample's
    fraction of score > 0 cells as one extra feature. A float mask is a per-cell weight
    (1 if flagged, else lambda) for weighted mean pooling: lambda 0 = prospector, 1 = all.
    """
    flagged = np.asarray(scores) > 0
    none = np.zeros(len(flagged), dtype=bool)
    out = {("all", None): none, ("prospector", None): flagged,
           ("all+frac", None): none, ("prospector+frac", None): flagged,
           ("non-prospector", None): ~flagged}
    for lam in lambdas:
        out[(f"weighted-{lam:g}", None)] = np.where(flagged, 1.0, lam).astype(np.float32)
    return out


def weighted_mean_pool(values, sample_id, w):
    """Per-sample weighted mean of `values` rows, samples sorted (as pool_sample_embeddings)."""
    sums = pd.DataFrame(values * w[:, None].astype(values.dtype)).groupby(sample_id).sum()
    return list(sums.index), sums.to_numpy() / pd.Series(w).groupby(sample_id).sum().to_numpy()[:, None]


def _check_weighted_mean_pool():
    import c2s_process as c2sp

    rng = np.random.default_rng(0)
    v, sid = rng.random((50, 4)), rng.choice(["a", "b", "c"], 50)
    obs = pd.DataFrame({"sample_id": sid, "is_salient": rng.random(50) > 0.5})
    _, ref = c2sp.pool_sample_embeddings(v, obs, cell_filter="all")
    assert np.allclose(weighted_mean_pool(v, sid, np.ones(50))[1], ref), "weights 1 != mean pool"
    _, ref = c2sp.pool_sample_embeddings(v, obs, cell_filter="salient")
    w = obs["is_salient"].to_numpy(float)
    assert np.allclose(weighted_mean_pool(v, sid, w)[1], ref), "0/1 weights != salient mean pool"
    # kw-cohort: weights 1 == all cells; 0/1 weights == salient cells (every sample here has one)
    import verifier_features as vf

    obs = obs.assign(concept=rng.integers(0, 3, 50))
    sw = {0: 0.5, 1: -1.0, 2: 2.0}
    kw = lambda o, **k: vf.compute_patient_concept_features(v, o, centroid_scope="global", sprite_weights=sw,
                                                            n_concepts=3, **k)[1]
    assert np.allclose(kw(obs, cell_weights=np.ones(50)), kw(obs)), "weights 1 != kw all"
    assert np.allclose(kw(obs, cell_weights=w), kw(obs, cell_filter="salient_hybrid")), "0/1 != kw salient"
    kp = lambda o, **k: vf.compute_patient_concept_features(v, o, centroid_scope="per_patient", sprite_weights=sw,
                                                            n_concepts=3, **k)[1]
    assert np.allclose(kp(obs, cell_weights=np.ones(50)), kp(obs)), "weights 1 != kw-patient all"
    assert np.allclose(kp(obs, cell_weights=w), kp(obs, cell_filter="salient_hybrid")), "0/1 != kw-patient salient"
    assert not np.allclose(kp(obs), kw(obs)), "kw-patient should differ from kw-cohort"


def features(values, obs, mask, arm, sw):
    import c2s_process as c2sp
    import verifier_features as vf

    if mask.dtype.kind == "f":  # per-cell weights (hypothesis_variants); caller skips arm "max"
        if arm == "mean":
            return weighted_mean_pool(values, obs["sample_id"].to_numpy(), mask)
        return vf.compute_patient_concept_features(values, obs, centroid_scope=_scope(arm), sprite_weights=sw,
                                                   cell_weights=mask)
    v_obs = obs.assign(is_salient=mask)
    cell_filter = "salient_hybrid" if mask.any() else "all"
    if arm in ("mean", "max"):
        return c2sp.pool_sample_embeddings(values, v_obs, cell_filter=cell_filter, pooling=arm)
    return vf.compute_patient_concept_features(values, v_obs, cell_filter=cell_filter,
                                               centroid_scope=_scope(arm), sprite_weights=sw)


def _scope(arm):
    return {"kw-cohort": "global", "kw-patient": "per_patient"}[arm]


def load_values(source):
    """(values, obs) for one source; combined sources concatenate their parts' columns per cell."""
    import verifier_features as vf

    if source not in COMBINED_SOURCES:
        return vf.load_node_attr(*ALL_SOURCES[source])
    parts = [vf.load_node_attr(*ALL_SOURCES[s]) for s in COMBINED_SOURCES[source]]
    obs = parts[0][1]
    key = pd.MultiIndex.from_frame(obs[["sample_id", "node"]])
    values = []
    for v, o in parts:
        idx = pd.MultiIndex.from_frame(o[["sample_id", "node"]]).get_indexer(key)
        assert (idx >= 0).all() and len(o) == len(obs), "combined parts don't cover the same cells"
        values.append(v[idx].astype(np.float32))
    return np.hstack(values), obs


def run_source(args):
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    import verifier_features as vf
    from train_verifiers import build_verifier_zoo
    from utils import deserialize, deserialize_model

    label_dict = deserialize(args.label_dict)
    model = deserialize_model(args.k2model_path)
    alpha, tau = model.hparams["alpha"], model.hparams["tau"]
    counts = pp.load_counts(rvs.DEFAULT_GRAPHS_DIR, args.k2model_path, 1, args.counts_cache)
    sids, X_sprite, y = pp.check_against_saved_model(counts, model, label_dict, deserialize(args.masks_cache))

    print(f"loading {args.source}")
    values, obs = load_values(args.source)
    order = pd.MultiIndex.from_frame(obs[["sample_id", "node"]])
    counts = counts.set_index(["sample_id", "node"]).loc[order].reset_index()  # row-align to values
    obs = obs.assign(concept=counts["concept"].to_numpy())
    print(f"  {values.shape}")

    clf = build_verifier_zoo()["elasticnet"]
    skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)
    rows, kernels = [], []
    for fold, (tr, te) in enumerate(skf.split(X_sprite, y)):
        B = pp.fit_inferential_kernel(X_sprite[tr], y[tr], alpha, tau)
        sw = pp.sprite_weights(B)
        kernels.append({"fold": fold, **{str(k): b for k, b in zip(pp.hash_keys(), B)}})
        scores = pp.cell_scores(counts, B)
        train_cells = obs["sample_id"].isin(np.asarray(sids)[tr]).to_numpy()
        flag_frac = pd.Series(np.asarray(scores) > 0).groupby(obs["sample_id"].to_numpy()).mean().reindex(sids).to_numpy()
        variants = (hypothesis_variants(scores, args.weights) if args.hypothesis_tests
                    else fold_variants(counts, scores, train_cells, args.n_seeds))
        for (variant, seed), mask in variants.items():
            frac = pd.Series(mask).groupby(obs["sample_id"].to_numpy()).mean().reindex(sids).to_numpy()
            for arm in args.arms:
                if mask.dtype.kind == "f" and arm == "max":
                    continue
                fs, X = features(values, obs, mask, arm, sw)
                assert list(fs) == list(sids), "feature rows out of sample order"
                if variant.endswith("+frac"):
                    X = np.hstack([X, flag_frac[:, None]])
                m = clone(clf).fit(X[tr], y[tr])
                p = m.predict_proba(X[te])[:, 1]
                rows.append({"source": args.source, "arm": arm, "variant": variant, "seed": seed, "fold": fold,
                             "auroc": roc_auc_score(y[te], p), "auprc": average_precision_score(y[te], p),
                             "flagged_c0": frac[y == 0].mean(), "flagged_c1": frac[y == 1].mean()})
                print(f"  fold {fold} {arm:9s} {variant}{'' if seed is None else seed}: "
                      f"AUROC {rows[-1]['auroc']:.3f}  AUPRC {rows[-1]['auprc']:.3f}", flush=True)
    tag = args.source.replace(":", "_") + ("" if args.arms == list(ARMS) else "_" + "-".join(args.arms))
    prefix = "hypothesis" if args.hypothesis_tests else "symmetric"  # keeps --plot-only's glob clean
    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, f"{prefix}_{tag}.csv"), index=False)
    if args.source == "raw34d" and not args.hypothesis_tests:  # identical for every source; written once
        pd.DataFrame(kernels).to_csv(os.path.join(args.output_dir, "symmetric_fold_kernels.csv"), index=False)
    print(f"saved {args.output_dir}/{prefix}_{tag}.csv")


# --- reference: the prospector's own features as a predictor ------------------------
def composition_baseline(label_dict_path, cv=5, counts_cache=os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl")):
    """
    Same elasticnet and folds, on each sample's sprite vector (concept counts + radius-r
    concept-pair counts, the features the prospector kernel is fit on) normalized to shares.
    No expression. Returns {"auroc", "auprc", "prevalence"} (means over folds).
    """
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from train_verifiers import build_verifier_zoo
    from utils import deserialize

    label_dict = deserialize(label_dict_path)
    sprites = pp.sprite_vectors(pd.read_pickle(counts_cache))
    sids = sorted(sprites)
    X = np.stack([sprites[s] for s in sids]).astype(float)
    X = np.hstack([X[:, :pp.N_CONCEPTS] / X[:, :pp.N_CONCEPTS].sum(1, keepdims=True),
                   X[:, pp.N_CONCEPTS:] / X[:, pp.N_CONCEPTS:].sum(1, keepdims=True)])
    y = np.array([label_dict[s] for s in sids])
    clf = build_verifier_zoo()["elasticnet"]
    scores = []
    for tr, te in StratifiedKFold(cv, shuffle=True, random_state=42).split(X, y):
        p = clone(clf).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        scores.append((roc_auc_score(y[te], p), average_precision_score(y[te], p)))
    auroc, auprc = np.mean(scores, axis=0)
    return {"auroc": auroc, "auprc": auprc, "prevalence": y.mean()}


# --- chart ---------------------------------------------------------------------
def plot(results, metric, output_path, cv, refs, main=True):
    """
    One row per (arm, source). Filled dot = all cells; open ring = prospector filter (fold-
    refit kernel, score > 0, both classes), joined by a line. Vertical references: the
    prospector's composition-only score, the label-injected encoder ceiling, chance.
    main=False (supplement) adds the encoder rows and gray marks for the per-sample rule and
    the symmetric nulls.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    S, INK, MUTED = rvs.SURFACE, rvs.INK, rvs.MUTED
    sources = [s for s in SOURCES if s in set(results["source"]) and not (main and s == "emb512d")]
    mk = rvs.source_markers(SOURCES)  # same marker per source as the label-aware charts; grayscale
    mean = results.groupby(["arm", "source", "variant"])[metric].mean()  # over folds (and seeds)
    ceiling = mean.get(("mean", "emb512d", "all"), np.nan)
    arms = [a for a in ARMS if a in set(results["arm"])]
    rows = [(arm, src) for arm in arms for src in sources]

    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(rows) + 2.2))
    ax.set_facecolor(S)
    ax.grid(True, axis="x", color=rvs.GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(rvs.BASELINE)
    ax.tick_params(colors=MUTED)
    ring = dict(ms=8, mew=2, zorder=4)
    ys = []
    for i, (arm, src) in enumerate(rows):
        y = i + 0.6 * arms.index(arm)  # gap between arm blocks
        ys.append(y)
        c, v = INK, lambda var: mean.get((arm, src, var), np.nan)
        ax.plot([v("all"), v("prospector")], [y, y], color=MUTED, linewidth=1.5, alpha=0.5, zorder=3)
        ax.plot(v("all"), y, mk[src], color=c, mec=c, **ring)
        ax.plot(v("prospector"), y, mk[src], color=S, mec=c, **ring)
        if main:
            continue
        ax.plot(v("prospector-local"), y, "+", color=MUTED, ms=8, mew=1.5, zorder=3)
        ax.plot(v("null-random"), y, "x", color=MUTED, ms=6, mew=1.5, zorder=3)
        ax.plot(v("null-concept"), y, "D", color=MUTED, mec=S, ms=5, zorder=3)
    chance = 0.5 if metric == "auroc" else refs["prevalence"]
    ax.axvline(chance, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.axvline(refs[metric], color=INK, linewidth=1.2)
    ax.axvline(ceiling, color=INK, linewidth=1.2, linestyle=(0, (1, 2)))
    ax.set_yticks(ys)
    name = {"raw34d": "Raw 34d", "emb512d": "Encoder 512d"}
    ax.set_yticklabels([f"{name.get(src, 'C2S ' + src.split(':')[-1])}  ·  {ARMS[arm]}" for arm, src in rows],
                       color=INK)
    ax.set_ylim(max(ys) + 0.6, -0.6)
    lo = min(0.4, np.floor(min(mean.min(), chance) * 20) / 20 - 0.02)  # never clip a dot
    ax.set_xlim(lo, 1.0)
    title = metric.upper()
    ax.set_xlabel(f"{title} (mean, {cv}-fold CV; prospector refit per fold)", color=INK)
    ax.set_title(f"Expression models vs prospector composition: {title}", color=INK, loc="left")
    handles = [Line2D([], [], marker=mk[s], ls="", color=INK, mec=INK, ms=8, label=s) for s in sources]
    handles += [
        Line2D([], [], marker="o", ls="", color=MUTED, mec=MUTED, ms=8, label="all cells"),
        Line2D([], [], marker="o", ls="", color=S, mec=MUTED, mew=2, ms=8,
               label="prospector cells only (score > 0, both classes)"),
    ]
    if not main:
        handles += [
            Line2D([], [], marker="+", ls="", color=MUTED, ms=8, mew=1.5, label="prospector, per-sample cutoff"),
            Line2D([], [], marker="x", ls="", color=MUTED, ms=6, mew=1.5, label="null: random cells, same count"),
            Line2D([], [], marker="D", ls="", color=MUTED, mec=S, ms=5, label="null: concept-matched random cells"),
        ]
    handles += [
        Line2D([], [], color=INK, lw=1.2, label=f"prospector composition only ({refs[metric]:.2f})"),
        Line2D([], [], color=INK, lw=1.2, ls=(0, (1, 2)), label=f"label-injected encoder ceiling ({ceiling:.2f})"),
        Line2D([], [], color=MUTED, ls=(0, (4, 3)), label=f"chance ({chance:.2f})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 1.0 / fig.get_figheight(), 1, 1))
    fig.savefig(output_path, dpi=200, facecolor="white")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=list(ALL_SOURCES), help="one feature source per run")
    p.add_argument("--source-index", type=int, default=None, help="index into SOURCES (Slurm array)")
    p.add_argument("--label-dict", default=rvs.DEFAULT_LABEL_DICT)
    p.add_argument("--k2model-path", default=rvs.DEFAULT_K2MODEL_PATH)
    p.add_argument("--counts-cache", default=os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl"))
    p.add_argument("--masks-cache", default=os.path.join(OUT_DIR, "labelfree_salient_masks.obj"))
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS), help="subset of arms to run")
    p.add_argument("--output-dir", default=OUT_DIR)
    p.add_argument("--plot-only", action="store_true", help="combine symmetric_*.csv into charts")
    p.add_argument("--hypothesis-tests", action="store_true",
                   help="run hypothesis_variants instead (writes hypothesis_<source>.csv)")
    p.add_argument("--weights", nargs="+", type=float, default=[0.1, 0.3],
                   help="non-flagged cell weights for --hypothesis-tests' weighted mean pooling")
    args = p.parse_args()
    if args.hypothesis_tests:
        _check_weighted_mean_pool()

    if args.plot_only:
        import glob

        paths = [f for s in SOURCES for f in sorted(glob.glob(os.path.join(
            args.output_dir, f"symmetric_{s.replace(':', '_')}*.csv")))]  # per-source, plus arm-subset reruns
        results = pd.concat([pd.read_csv(f) for f in paths], ignore_index=True)
        results = results[results.arm != "kw-patient"]  # supp charts predate this arm
        results.to_csv(os.path.join(args.output_dir, "symmetric_results_all.csv"), index=False)
        refs = composition_baseline(args.label_dict, args.cv, args.counts_cache)
        print(f"prospector composition only: AUROC {refs['auroc']:.3f}  AUPRC {refs['auprc']:.3f}")
        for metric in ("auroc", "auprc"):
            for main_fig, suffix in ((True, ""), (False, "_supp")):
                out = os.path.join(args.output_dir, f"symmetric_saliency_{metric}{suffix}.png")
                plot(results, metric, out, args.cv, refs, main=main_fig)
                print(f"saved {out}")
        return
    if args.source_index is not None:
        args.source = list(ALL_SOURCES)[args.source_index]
    run_source(args)


if __name__ == "__main__":
    main()
