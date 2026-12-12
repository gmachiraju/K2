"""
Class specificity of every grid-search prospector configuration (2026-12-10; Gautam: "which configs have low
firing on class-0 cells and fire precisely on class-1 cells?"). Diagnostic first; NOT a selection criterion yet.

One Slurm array task per (K, r) pair (104 pairs; the 5 kernel settings share the neighborhood counts):
  1. count each cell's concept and its r-hop neighbor concepts in all 254 graphs (prospect_population, any K);
  2. for each kernel setting (inferential alpha / tau, or predictive elastic net with lambda), refit the kernel on
     the training samples of StratifiedKFold(5, shuffle, 42) over samples (as run_symmetric_saliency) and score
     the held-out samples' cells;
  3. flagged = score > 0 (the symmetric rule) and, for reference, the original per-sample min-max + Otsu rule.
Metrics, pooled over held-out folds (cells of held-out samples):
  c0_rate / c1_rate   fraction of class-0 / class-1 cells flagged
  precision           share of flagged cells that belong to class-1 samples (base = class-1 cell share)
  frac_auroc          AUROC of the per-sample flagged fraction for the sample's class
The all-sample refit is compared with the saved kernel (max |diff| reported, not asserted for the predictive
variant, whose saga fit can drift across sklearn versions).
Writes <out-dir>/spec_k{K}_r{r}.csv (one row per kernel setting x rule) and caches counts in <cache-dir>.

Usage: python config_specificity_scan.py --pair-index 0 [--n-procs 8]
       python config_specificity_scan.py --list         # the 104 (K, r) pairs in index order
       python config_specificity_scan.py --self-check   # K = 12 paper model reproduces outputs/ cached results
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import prospect_population as pp
import run_verifier_suite as rvs

GRID = os.path.join(os.path.dirname(rvs.DEFAULT_K2MODEL_PATH))
NAME = re.compile(r"k(\d+)_r(\d+)_alpha([^_]+)_tau([^_]+)_lam(.+)\.model$")
SCRATCH = os.environ.get("SCRATCH", "/tmp")


def grid_models():
    rows = []
    for p in sorted(glob.glob(os.path.join(GRID, "*.model"))):
        k, r, a, t, l = NAME.search(os.path.basename(p)).groups()
        rows.append(dict(K=int(k), r=int(r), alpha=float(a), tau=float(t), lam=float(l), path=p))
    return pd.DataFrame(rows)


def pairs(models):
    return models[["K", "r"]].drop_duplicates().sort_values(["K", "r"]).reset_index(drop=True)


def fit_predictive_kernel(X, y, lam):
    """K2Model.tfidf + train_predictive_k2 (StandardScaler + elastic-net logistic, saga, random_state 0)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    n = X.shape[0]
    idf = np.log(n / (1 + np.count_nonzero(X, axis=0)))
    X = StandardScaler().fit_transform(X / X.sum(axis=1, keepdims=True) * idf)
    clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=lam, random_state=0, max_iter=3000)
    return clf.fit(X, np.asarray(y).astype(int)).coef_[0]


def fit_kernel(row, X, y):
    if np.isnan(row.alpha):
        return fit_predictive_kernel(X, y, row.lam)
    return pp.fit_inferential_kernel(X, y, row.alpha, row.tau)


def rates(flag, cell_y, frac, sample_y):
    from sklearn.metrics import roc_auc_score

    c1, c0 = flag[cell_y == 1], flag[cell_y == 0]
    nf = flag.sum()
    return dict(c0_rate=c0.mean(), c1_rate=c1.mean(), rate_ratio=c1.mean() / max(c0.mean(), 1e-12),
                precision=(cell_y[flag] == 1).mean() if nf else np.nan, base_c1_share=(cell_y == 1).mean(),
                frac_auroc=roc_auc_score(sample_y, frac))


def evaluate(counts, models, label_dict):
    from sklearn.model_selection import StratifiedKFold

    sprites = pp.sprite_vectors(counts)
    sids = np.array(sorted(sprites))
    X = np.stack([sprites[s] for s in sids])
    y = np.array([int(label_dict[s]) for s in sids])
    cell_sid = counts["sample_id"].to_numpy()
    cell_y = np.array([int(label_dict[s]) for s in cell_sid])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(sids, y))
    out = []
    for row in models.itertuples():
        from utils import deserialize_model

        saved = deserialize_model(row.path).B
        B_all = fit_kernel(row, X, y)
        diff = float(np.max(np.abs(B_all - saved)))
        held = {"sign": np.zeros(len(counts), bool), "otsu-sample": np.zeros(len(counts), bool)}
        for tr, te in folds:
            B = fit_kernel(row, X[tr], y[tr])
            m = np.isin(cell_sid, sids[te])
            s = pp.cell_scores(counts[m], B)
            held["sign"][m] = s > 0
            held["otsu-sample"][m] = pp.per_sample_otsu(s, cell_sid[m])
        insample = {"sign": pp.cell_scores(counts, saved) > 0}
        for setting, flags in (("heldout", held), ("insample-saved", insample)):
            for rule, flag in flags.items():
                frac = pd.Series(flag).groupby(cell_sid).mean().reindex(sids).to_numpy()
                out.append(dict(K=row.K, r=row.r, alpha=row.alpha, tau=row.tau, lam=row.lam, kernel=setting,
                                rule=rule, n_nonzero=int(np.count_nonzero(saved)), refit_max_abs_diff=diff,
                                **rates(flag, cell_y, frac, y)))
    return pd.DataFrame(out)


def counts_for(model_path, n_procs, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    tag = re.sub(r"_alpha.*", "", os.path.basename(model_path))
    return pp.load_counts(rvs.DEFAULT_GRAPHS_DIR, model_path, n_procs, os.path.join(cache_dir, f"counts_{tag}.pkl"))


def self_check():
    """K = 12, r = 5 grid counts == the paper's cached counts; held-out sign rates match a direct recomputation."""
    from utils import deserialize

    cached = pd.read_pickle(os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "prospect_neighbor_counts.pkl"))
    assert pp._k_of_counts(cached) == 12
    models = grid_models()
    sel = models[(models.K == 12) & (models.r == 5) & (models.alpha > 1e9) & (models.tau == 1)]
    assert len(sel) == 1 and os.path.samefile(sel.path.iloc[0], rvs.DEFAULT_K2MODEL_PATH), sel
    res = evaluate(cached, sel, deserialize(rvs.DEFAULT_LABEL_DICT))
    assert (res.refit_max_abs_diff < 1e-9).all(), res.refit_max_abs_diff
    ins = res[(res.kernel == "insample-saved") & (res.rule == "sign")].iloc[0]
    s = pp.cell_scores(cached, deserialize_model_B())
    assert np.isclose(ins.c0_rate, (s[cached.sample_id.map(deserialize(rvs.DEFAULT_LABEL_DICT)).to_numpy() == 0] > 0).mean())
    print(res.round(3).to_string(index=False))
    print("self-check OK")


def deserialize_model_B():
    from utils import deserialize_model

    return deserialize_model(rvs.DEFAULT_K2MODEL_PATH).B


def main():
    from utils import deserialize

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair-index", type=int)
    ap.add_argument("--n-procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--out-dir", default=os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "config_specificity"))
    ap.add_argument("--cache-dir", default=os.path.join(SCRATCH, "k2_config_counts"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    models = grid_models()
    P = pairs(models)
    if args.list:
        print(len(models), "models;", len(P), "(K, r) pairs")
        print(P.to_string())
        return
    if args.self_check:
        return self_check()
    K, r = P.iloc[args.pair_index]
    sel = models[(models.K == K) & (models.r == r)]
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"spec_k{K}_r{r}.csv")
    if os.path.exists(out):
        print("exists:", out)
        return
    counts = counts_for(sel.path.iloc[0], args.n_procs, args.cache_dir)
    assert pp._k_of_counts(counts) == K, (pp._k_of_counts(counts), K)
    res = evaluate(counts, sel, deserialize(rvs.DEFAULT_LABEL_DICT))
    res.to_csv(out, index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
