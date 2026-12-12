"""
Stage 2 leak-free region-level evaluation + score > 0 compactness comparison across Pareto finalists.

Addresses all leaks in src/test_signal.py without editing it (Step3 depends on it):
  Fix 1: Sample-grouped 5-fold CV (StratifiedKFold over the 254 samples, repeated over 5 seeds),
         StandardScaler fit strictly inside each training fold, AND prospector kernel refit per fold
         on training samples only.
  Fix 2: Within-sample control: every class-1 salient connected component is paired with a random
         connected subgraph of the EXACT same size in the SAME class-1 sample (BFS frontier growth).
         Tests both (a) whether a sample-grouped classifier can tell salient vs same-size random CCs
         within class-1 patients, (b) whether a leak-free patient-class probe scores salient CCs
         higher than same-size random CCs from the same biopsy (paired win-rate & delta), and
         (c) how much of the class-1 vs class-0 region AUROC exceeds a size-matched random control.
  Fix 5: Random-region AUROC vs region size curve (1..1000 cells + full graph), max & mean pooling,
         for both label-informed encoder embeddings (emb512d) and label-free raw markers (raw34d),
         comparing leak-free sample-grouped CV against the original leaky region-level split.

Also computes exact score > 0 spatial compactness (RP, MRD over non-empty samples, fraction of
non-empty samples, CC counts and sizes) for the selected model (idx 41, both sign and otsu-sample)
and the Pareto finalist models from config_specificity_all.csv, plus the encoder+classifier
cell-prob baseline.

Outputs written to notebooks/spatial-bio/outputs/region_eval_leakfree/:
  - pareto_compactness_and_region_eval.csv
  - size_curve_leakfree.csv
  - size_filter_curve_leakfree.csv

Usage:
  python src/region_eval_leakfree.py [--seeds 42 43 44 45 46] [--smoke]
"""
import argparse
import glob
import os
import pickle
import sys
import time
import warnings

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import prospect_population as pp
import run_verifier_suite as rvs

warnings.filterwarnings("ignore")

SCRATCH = os.environ.get("SCRATCH", "/tmp")
COUNTS_CACHE_DIR = os.path.join(SCRATCH, "k2_config_counts")
BASELINE_PROB_DIR = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/for_ml/baseline_saliency"
)
SPEC_CSV = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "config_specificity_all.csv")
OUT_DIR = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "region_eval_leakfree")

# Selected model + Pareto finalists + Supp Fig 5C/D reference models
TARGET_CONFIGS = [
    # (label, idx, K, r, alpha, tau, rule)
    ("idx41_K12_r5_sign", 41, 12, 5, 1e10, 1.0, "sign"),
    ("idx41_K12_r5_otsu", 41, 12, 5, 1e10, 1.0, "otsu-sample"),
    ("idx466_K13_r1_sign", 466, 13, 1, 1e10, 1.0, "sign"),
    ("idx107_K13_r2_sign", 107, 13, 2, 1e10, 1.0, "sign"),
    ("idx378_K13_r3_sign", 378, 13, 3, 1e10, 1.0, "sign"),
    ("idx39_K13_r4_sign", 39, 13, 4, 1e10, 1.0, "sign"),
    ("idx166_K14_r5_sign", 166, 14, 5, 1e10, 1.0, "sign"),
    ("idx317_K15_r3_sign", 317, 15, 3, 1e10, 1.0, "sign"),
    ("idx160_K19_r1_sign", 160, 19, 1, 1e10, 1.0, "sign"),
    ("idx119_K19_r3_sign", 119, 19, 3, 1e10, 1.0, "sign"),
    ("idx221_K19_r4_sign", 221, 19, 4, 1e10, 1.0, "sign"),
    ("idx372_K20_r1_sign", 372, 20, 1, 1e10, 1.0, "sign"),
]


def _sample_id(path):
    return int(os.path.basename(path).split("_")[0].split(".")[0].lstrip("S"))


def load_all_graphs(graphs_dir, label_dict, prob_dir=BASELINE_PROB_DIR):
    """Load all 254 graphs once into compact numpy arrays + integer adjacency lists."""
    t0 = time.time()
    prob_paths = {_sample_id(p): p for p in glob.glob(os.path.join(prob_dir, "*.obj"))}
    graphs = {}
    paths = sorted(glob.glob(os.path.join(graphs_dir, "*.obj")))
    for p in paths:
        sid = _sample_id(p)
        if sid not in label_dict:
            continue
        with open(p, "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        n_nodes = len(nodes)
        adj = [[] for _ in range(n_nodes)]
        for u, v in G.edges():
            iu, iv = node_to_idx[u], node_to_idx[v]
            if iu != iv:
                adj[iu].append(iv)
                adj[iv].append(iu)
        adj = [np.array(nb, dtype=np.int32) for nb in adj]
        emb = np.stack([np.asarray(G.nodes[n]["emb"], dtype=np.float32) for n in nodes])
        raw = np.stack([np.asarray(G.nodes[n]["raw"], dtype=np.float32) for n in nodes])

        cell_prob = None
        if sid in prob_paths:
            with open(prob_paths[sid], "rb") as f:
                Gp = pickle.load(f)
            if len(Gp) == n_nodes:
                vals = []
                ok = True
                for n in nodes:
                    if n in Gp.nodes and "cell-prob" in Gp.nodes[n]:
                        vals.append(float(np.ravel(Gp.nodes[n]["cell-prob"])[0]))
                    else:
                        ok = False
                        break
                if ok:
                    cell_prob = np.array(vals, dtype=np.float32)

        graphs[sid] = dict(
            sid=sid,
            y=int(label_dict[sid]),
            n=n_nodes,
            nodes=np.array(nodes),
            node_to_idx=node_to_idx,
            adj=adj,
            emb=emb,
            raw=raw,
            cell_prob=cell_prob,
        )
    print(f"Loaded {len(graphs)} graphs in {time.time() - t0:.1f}s "
          f"(cell_prob available for {sum(g['cell_prob'] is not None for g in graphs.values())})", flush=True)
    return graphs


def connected_components_from_mask(adj, mask):
    """Fast BFS connected components over boolean node mask. Returns list of np.ndarray indices."""
    n = len(adj)
    visited = ~mask
    ccs = []
    for start in np.flatnonzero(mask):
        if visited[start]:
            continue
        visited[start] = True
        comp = [int(start)]
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    comp.append(int(v))
        ccs.append(np.array(comp, dtype=np.int32))
    return ccs


def sample_connected_subgraph(adj, target_size, rng):
    """Sample a connected subgraph of exact size min(target_size, comp_size) via randomized frontier growth."""
    n = len(adj)
    target_size = min(int(target_size), n)
    if target_size <= 1:
        return np.array([int(rng.integers(0, n))], dtype=np.int32)

    best = None
    for _ in range(5):
        start = int(rng.integers(0, n))
        selected = [start]
        in_sel = {start}
        frontier = []
        in_front = set()
        for nb in adj[start]:
            nbi = int(nb)
            if nbi not in in_sel and nbi not in in_front:
                frontier.append(nbi)
                in_front.add(nbi)
        while len(selected) < target_size and frontier:
            pos = int(rng.integers(0, len(frontier)))
            u = frontier[pos]
            frontier[pos] = frontier[-1]
            frontier.pop()
            in_front.discard(u)
            selected.append(u)
            in_sel.add(u)
            for nb in adj[u]:
                nbi = int(nb)
                if nbi not in in_sel and nbi not in in_front:
                    frontier.append(nbi)
                    in_front.add(nbi)
        if len(selected) >= target_size:
            return np.array(selected, dtype=np.int32)
        if best is None or len(selected) > len(best):
            best = selected
    return np.array(best, dtype=np.int32)


def pool_ccs(feat, ccs, pool="max"):
    if not ccs:
        return np.empty((0, feat.shape[1]), dtype=np.float32)
    if pool == "max":
        return np.stack([feat[c].max(axis=0) for c in ccs])
    return np.stack([feat[c].mean(axis=0) for c in ccs])


def fit_eval_logreg(X_tr, y_tr, X_te, y_te):
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return np.nan
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=300, tol=1e-3, C=1.0, solver="lbfgs", random_state=0)),
    ])
    pipe.fit(X_tr, y_tr)
    prob = pipe.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y_te, prob))


def eval_leaky_split(X, y, seed):
    """Exact reproduction of test_signal.test_of_signal's leaky protocol (global scaler + region split)."""
    if len(np.unique(y)) < 2 or len(y) < 10:
        return np.nan
    Xs = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(Xs, y, test_size=0.2, random_state=seed, stratify=y)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return np.nan
    clf = LogisticRegression(max_iter=300, tol=1e-3, C=1.0, solver="lbfgs", random_state=0)
    clf.fit(X_tr, y_tr)
    return float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))


def run_size_curve(graphs, sids, y_sample, seeds, sizes, n_per_sample=10):
    """Fix 5: random-region AUROC vs region size under leak-free sample-grouped CV vs leaky split."""
    print("\n=== Running Fix 5: Region-size saturation curve ===", flush=True)
    rows = []
    for feat_key in ("emb", "raw"):
        # Full-graph reference first
        for pool in ("max", "mean"):
            X_full = np.stack([
                graphs[s][feat_key].max(axis=0) if pool == "max" else graphs[s][feat_key].mean(axis=0)
                for s in sids
            ])
            leakfree_aucs = []
            leaky_aucs = []
            for seed in seeds:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr, te in skf.split(sids, y_sample):
                    leakfree_aucs.append(fit_eval_logreg(X_full[tr], y_sample[tr], X_full[te], y_sample[te]))
                leaky_aucs.append(eval_leaky_split(X_full, y_sample, seed))
            rows.append(dict(
                feature=feat_key, pool=pool, size="full_graph", size_num=-1,
                n_regions=len(X_full),
                auroc_leakfree_mean=float(np.nanmean(leakfree_aucs)),
                auroc_leakfree_sd=float(np.nanstd(leakfree_aucs)),
                auroc_leaky_mean=float(np.nanmean(leaky_aucs)),
                auroc_leaky_sd=float(np.nanstd(leaky_aucs)),
            ))
            print(f"  {feat_key:3s} {pool:4s} full_graph: leakfree={np.nanmean(leakfree_aucs):.3f}±{np.nanstd(leakfree_aucs):.3f} "
                  f"leaky={np.nanmean(leaky_aucs):.3f}", flush=True)

    # Size-specific random connected subgraphs (draw once per seed so regions vary across seeds too!)
    for sz in sizes:
        t0 = time.time()
        acc = {(f, p): {"lf": [], "lk": []} for f in ("emb", "raw") for p in ("max", "mean")}
        for seed in seeds:
            rng = np.random.default_rng(seed * 10000 + sz)
            # Sample n_per_sample connected regions per biopsy
            reg_sids = []
            reg_y = []
            feats = {(f, p): [] for f in ("emb", "raw") for p in ("max", "mean")}
            for s, y in zip(sids, y_sample):
                g = graphs[s]
                ccs = [sample_connected_subgraph(g["adj"], sz, rng) for _ in range(n_per_sample)]
                reg_sids.extend([s] * len(ccs))
                reg_y.extend([y] * len(ccs))
                for f in ("emb", "raw"):
                    for p in ("max", "mean"):
                        feats[(f, p)].append(pool_ccs(g[f], ccs, pool=p))
            reg_sids = np.array(reg_sids)
            reg_y = np.array(reg_y)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(skf.split(sids, y_sample))
            for f in ("emb", "raw"):
                for p in ("max", "mean"):
                    X = np.vstack(feats[(f, p)])
                    for tr_idx, te_idx in folds:
                        tr_m = np.isin(reg_sids, sids[tr_idx])
                        te_m = np.isin(reg_sids, sids[te_idx])
                        acc[(f, p)]["lf"].append(fit_eval_logreg(X[tr_m], reg_y[tr_m], X[te_m], reg_y[te_m]))
                    acc[(f, p)]["lk"].append(eval_leaky_split(X, reg_y, seed))
        for f in ("emb", "raw"):
            for p in ("max", "mean"):
                lf = acc[(f, p)]["lf"]
                lk = acc[(f, p)]["lk"]
                rows.append(dict(
                    feature=f, pool=p, size=str(sz), size_num=int(sz),
                    n_regions=len(sids) * n_per_sample,
                    auroc_leakfree_mean=float(np.nanmean(lf)),
                    auroc_leakfree_sd=float(np.nanstd(lf)),
                    auroc_leaky_mean=float(np.nanmean(lk)),
                    auroc_leaky_sd=float(np.nanstd(lk)),
                ))
        print(f"  size={sz:4d} ({time.time()-t0:.1f}s): "
              f"emb-max lf={np.nanmean(acc[('emb','max')]['lf']):.3f} (lk={np.nanmean(acc[('emb','max')]['lk']):.3f}) | "
              f"raw-max lf={np.nanmean(acc[('raw','max')]['lf']):.3f} (lk={np.nanmean(acc[('raw','max')]['lk']):.3f})",
              flush=True)
    return pd.DataFrame(rows)


def compute_compactness_stats(graphs, sids, y_sample, masks_by_sid):
    """Exact spatial compactness (RP, MRD, CC counts & sizes) over class-1 and class-0 samples."""
    c1_rps, c0_rps = [], []
    c1_mrds, c0_mrds = [], []
    c1_nccs, c1_cc_sizes = [], []
    c1_cells_gt10, c1_cells_tot = 0, 0
    c0_flags, c0_tot = 0, 0
    c1_flags, c1_tot = 0, 0
    fracs = []
    for s, y in zip(sids, y_sample):
        g = graphs[s]
        m = masks_by_sid[s]
        rp = float(m.mean())
        fracs.append(rp)
        ccs = connected_components_from_mask(g["adj"], m)
        sizes = [len(c) for c in ccs]
        mrd = (len(sizes) / float(np.mean(sizes))) if sizes else np.nan
        if y == 1:
            c1_rps.append(rp)
            c1_mrds.append(mrd)
            c1_nccs.append(len(sizes))
            c1_cc_sizes.extend(sizes)
            c1_cells_gt10 += sum(sz for sz in sizes if sz > 10)
            c1_cells_tot += sum(sizes)
            c1_flags += int(m.sum())
            c1_tot += len(m)
        else:
            c0_rps.append(rp)
            c0_mrds.append(mrd)
            c0_flags += int(m.sum())
            c0_tot += len(m)
    base = c1_tot / (c0_tot + c1_tot)
    prec = c1_flags / (c1_flags + c0_flags) if (c1_flags + c0_flags) > 0 else np.nan
    c0_rate = c0_flags / c0_tot
    c1_rate = c1_flags / c1_tot
    return dict(
        c0_rate=c0_rate,
        c1_rate=c1_rate,
        rate_ratio=c1_rate / max(c0_rate, 1e-12),
        precision=prec,
        lift=prec - base if not np.isnan(prec) else np.nan,
        frac_auroc=float(roc_auc_score(y_sample, fracs)),
        c1_rp_median=float(np.median(c1_rps)),
        c0_rp_median=float(np.median(c0_rps)),
        c1_frac_nonempty=float(np.mean([r > 0 for r in c1_rps])),
        c0_frac_nonempty=float(np.mean([r > 0 for r in c0_rps])),
        c1_mrd_median=float(np.nanmedian(c1_mrds)) if np.any(~np.isnan(c1_mrds)) else np.nan,
        c0_mrd_median=float(np.nanmedian(c0_mrds)) if np.any(~np.isnan(c0_mrds)) else np.nan,
        c1_n_ccs_median=float(np.median(c1_nccs)),
        c1_cc_size_median=float(np.median(c1_cc_sizes)) if c1_cc_sizes else np.nan,
        c1_cc_size_mean=float(np.mean(c1_cc_sizes)) if c1_cc_sizes else np.nan,
        c1_share_in_cc_gt10=float(c1_cells_gt10 / c1_cells_tot) if c1_cells_tot > 0 else np.nan,
    )


def masks_from_scores(counts_by_sid, scores_by_sid, rule):
    if rule in ("otsu-sample", "otsu-raw"):
        from skimage.filters import threshold_otsu
    out = {}
    for sid, s in scores_by_sid.items():
        if rule == "sign":
            out[sid] = s > 0
        elif rule == "otsu-sample":
            lo, hi = s.min(), s.max()
            if hi > lo:
                r = (s - lo) / (hi - lo)
                out[sid] = r > threshold_otsu(r)
            else:
                out[sid] = np.zeros(len(s), dtype=bool)
        elif rule == "prob>0.5":
            out[sid] = s > 0.5
        elif rule == "otsu-raw":
            if np.max(s) > np.min(s):
                out[sid] = s > threshold_otsu(s)
            else:
                out[sid] = np.zeros(len(s), dtype=bool)
        else:
            raise ValueError(rule)
    return out


def evaluate_config_leakfree(
    name, idx, K, r, alpha, tau, rule,
    graphs, sids, y_sample, seeds,
    counts_df=None, fixed_scores_by_sid=None,
    cutoffs=(0, 1, 10, 25),
):
    """
    Full leak-free evaluation of one model configuration (or cell-prob baseline):
      - Compactness on pooled held-out fold-refit masks (seed 42)
      - 5 seeds x 5 folds sample-grouped CV with kernel refit strictly inside each training fold
      - Tests: asym_prospector, sym_prospector, matched_random, within_c1_sal_vs_rand,
               within_c1_probe_winrate & delta, asym_pooled, sym_pooled, size-filtered curves
      - Both emb512d and raw34d!
    """
    t0 = time.time()
    is_prospector = counts_df is not None
    if is_prospector:
        sprites = pp.sprite_vectors(counts_df)
        X_spr = np.stack([sprites[s] for s in sids])
        # Pre-slice per-sample counts aligned to graphs[s]["nodes"]!
        k_cols = pp.count_cols(K)
        per_sid_c = {}
        per_sid_N = {}
        for sid, sub in counts_df.groupby("sample_id", sort=False):
            if sid not in graphs:
                continue
            g = graphs[sid]
            assert len(sub) == g["n"], f"node count mismatch for S{sid}: {len(sub)} vs {g['n']}"
            # Align counts rows to g["nodes"] order (both are sorted by node id)
            idx_order = np.array([g["node_to_idx"][n] for n in sub["node"].to_numpy()])
            c_arr = np.empty(g["n"], dtype=np.int32)
            N_arr = np.empty((g["n"], K), dtype=np.int32)
            c_arr[idx_order] = sub["concept"].to_numpy()
            N_arr[idx_order] = sub[k_cols].to_numpy()
            per_sid_c[sid] = c_arr
            per_sid_N[sid] = N_arr
        B_all = pp.fit_inferential_kernel(X_spr, y_sample, alpha, tau)
        n_nonzero = int(np.count_nonzero(B_all))
    else:
        n_nonzero = 0

    def score_all_with_B(B):
        w_node, W = pp.kernel_arrays(B)
        return {s: w_node[per_sid_c[s]] + (W[per_sid_c[s]] * per_sid_N[s]).sum(axis=1) for s in sids}

    # 1. Held-out compactness (seed=42, pooled over the 5 folds)
    if is_prospector:
        ho_masks = {}
        skf42 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr_i, te_i in skf42.split(sids, y_sample):
            B_tr = pp.fit_inferential_kernel(X_spr[tr_i], y_sample[tr_i], alpha, tau)
            te_scores = {}
            w_node, W = pp.kernel_arrays(B_tr)
            for s in sids[te_i]:
                te_scores[s] = w_node[per_sid_c[s]] + (W[per_sid_c[s]] * per_sid_N[s]).sum(axis=1)
            ho_masks.update(masks_from_scores(None, te_scores, rule))
    else:
        ho_masks = masks_from_scores(None, fixed_scores_by_sid, rule)

    comp_stats = compute_compactness_stats(graphs, sids, y_sample, ho_masks)

    # 2. Leak-free 5 seeds x 5 folds region evaluation
    metrics_acc = {}
    for f in ("emb", "raw"):
        metrics_acc[f] = {
            "asym_prosp": [],
            "sym_prosp": [],
            "matched_rand": [],
            "within_c1_cls": [],
            "within_c1_probe_win": [],
            "within_c1_probe_delta": [],
            "asym_pooled": [],
            "sym_pooled": [],
            "asym_leaky": [],
        }
        for c in cutoffs:
            metrics_acc[f][f"asym_gt{c}"] = []
            metrics_acc[f][f"sym_gt{c}"] = []
            metrics_acc[f][f"rand_gt{c}"] = []

    for seed in seeds:
        rng = np.random.default_rng(seed * 997 + (idx if idx >= 0 else 777))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(skf.split(sids, y_sample))

        # Leaky comparison once per seed using pooled held-out masks (to compare directly to test_signal)
        # (We only need it for seed 42..46 on ho_masks)
        for fold_i, (tr_i, te_i) in enumerate(folds):
            tr_set = set(sids[tr_i].tolist())
            te_set = set(sids[te_i].tolist())
            if is_prospector:
                B_tr = pp.fit_inferential_kernel(X_spr[tr_i], y_sample[tr_i], alpha, tau)
                scores = score_all_with_B(B_tr)
                fold_masks = masks_from_scores(None, scores, rule)
            else:
                fold_masks = ho_masks

            # Extract CCs for all samples under this fold's leak-free kernel
            ccs_by_sid = {}
            c1_tr_sizes, c1_te_sizes = [], []
            for s, y in zip(sids, y_sample):
                ccs = connected_components_from_mask(graphs[s]["adj"], fold_masks[s])
                ccs_by_sid[s] = ccs
                if y == 1:
                    if s in tr_set:
                        c1_tr_sizes.extend([len(c) for c in ccs])
                    else:
                        c1_te_sizes.extend([len(c) for c in ccs])

            if not c1_tr_sizes or not c1_te_sizes:
                continue

            # For each class-1 sample: pair each salient CC with a same-size random CC in SAME sample!
            c1_rand_ccs = {}
            for s, y in zip(sids, y_sample):
                if y == 1:
                    adj = graphs[s]["adj"]
                    c1_rand_ccs[s] = [sample_connected_subgraph(adj, len(c), rng) for c in ccs_by_sid[s]]

            # For each class-0 sample: sample size-matched random CCs from train/test class-1 size distribution
            # (matching total count proportionally to class-1 CCs per class-0 sample, like test_signal.py)
            n0_tr = int(np.sum(y_sample[tr_i] == 0))
            n0_te = int(np.sum(y_sample[te_i] == 0))
            k0_tr = max(len(c1_tr_sizes) // max(n0_tr, 1), 1)
            k0_te = max(len(c1_te_sizes) // max(n0_te, 1), 1)
            c0_rand_ccs = {}
            for s, y in zip(sids, y_sample):
                if y == 0:
                    adj = graphs[s]["adj"]
                    if s in tr_set:
                        szs = rng.choice(c1_tr_sizes, size=k0_tr)
                    else:
                        szs = rng.choice(c1_te_sizes, size=k0_te)
                    c0_rand_ccs[s] = [sample_connected_subgraph(adj, int(sz), rng) for sz in szs]

            for f in ("emb", "raw"):
                # Gather pooled region arrays + sizes + sample_ids
                def build_set(split_set, c1_dict, c0_dict):
                    Xs, ys, szs, sid_list = [], [], [], []
                    for s, y in zip(sids, y_sample):
                        if s not in split_set:
                            continue
                        ccs = c1_dict[s] if y == 1 else c0_dict[s]
                        if not ccs:
                            continue
                        Xs.append(pool_ccs(graphs[s][f], ccs, "max"))
                        ys.extend([y] * len(ccs))
                        szs.extend([len(c) for c in ccs])
                        sid_list.extend([s] * len(ccs))
                    if not Xs:
                        return np.empty((0, graphs[sids[0]][f].shape[1])), np.array([]), np.array([]), np.array([])
                    return np.vstack(Xs), np.array(ys), np.array(szs), np.array(sid_list)

                # A. Asymmetric prospector: C1 salient vs C0 size-matched random
                Xa_tr, ya_tr, sza_tr, _ = build_set(tr_set, ccs_by_sid, c0_rand_ccs)
                Xa_te, ya_te, sza_te, _ = build_set(te_set, ccs_by_sid, c0_rand_ccs)
                metrics_acc[f]["asym_prosp"].append(fit_eval_logreg(Xa_tr, ya_tr, Xa_te, ya_te))

                # B. Symmetric prospector: C1 salient vs C0 salient
                Xs_tr, ys_tr, szs_tr, _ = build_set(tr_set, ccs_by_sid, ccs_by_sid)
                Xs_te, ys_te, szs_te, _ = build_set(te_set, ccs_by_sid, ccs_by_sid)
                metrics_acc[f]["sym_prosp"].append(fit_eval_logreg(Xs_tr, ys_tr, Xs_te, ys_te))

                # C. Matched random control: C1 same-size random vs C0 same-size random
                Xr_tr, yr_tr, szr_tr, _ = build_set(tr_set, c1_rand_ccs, c0_rand_ccs)
                Xr_te, yr_te, szr_te, _ = build_set(te_set, c1_rand_ccs, c0_rand_ccs)
                metrics_acc[f]["matched_rand"].append(fit_eval_logreg(Xr_tr, yr_tr, Xr_te, yr_te))

                # Size-filtered curves (Supp Fig 5C)
                for c in cutoffs:
                    if c == 0:
                        metrics_acc[f]["asym_gt0"].append(metrics_acc[f]["asym_prosp"][-1])
                        metrics_acc[f]["sym_gt0"].append(metrics_acc[f]["sym_prosp"][-1])
                        metrics_acc[f]["rand_gt0"].append(metrics_acc[f]["matched_rand"][-1])
                    else:
                        metrics_acc[f][f"asym_gt{c}"].append(
                            fit_eval_logreg(Xa_tr[sza_tr > c], ya_tr[sza_tr > c], Xa_te[sza_te > c], ya_te[sza_te > c])
                        )
                        metrics_acc[f][f"sym_gt{c}"].append(
                            fit_eval_logreg(Xs_tr[szs_tr > c], ys_tr[szs_tr > c], Xs_te[szs_te > c], ys_te[szs_te > c])
                        )
                        metrics_acc[f][f"rand_gt{c}"].append(
                            fit_eval_logreg(Xr_tr[szr_tr > c], yr_tr[szr_tr > c], Xr_te[szr_te > c], yr_te[szr_te > c])
                        )

                # D. Within-sample control (Fix 2):
                # D1: Can a sample-grouped classifier distinguish C1 salient CCs from SAME-SIZE random CCs in SAME C1 samples?
                def build_within_c1(split_set):
                    Xsal, Xrnd = [], []
                    for s, y in zip(sids, y_sample):
                        if y != 1 or s not in split_set or not ccs_by_sid[s]:
                            continue
                        Xsal.append(pool_ccs(graphs[s][f], ccs_by_sid[s], "max"))
                        Xrnd.append(pool_ccs(graphs[s][f], c1_rand_ccs[s], "max"))
                    if not Xsal:
                        return None, None
                    return np.vstack(Xsal), np.vstack(Xrnd)

                Xsal_tr, Xrnd_tr = build_within_c1(tr_set)
                Xsal_te, Xrnd_te = build_within_c1(te_set)
                if Xsal_tr is not None and Xsal_te is not None:
                    Xw_tr = np.vstack([Xsal_tr, Xrnd_tr])
                    yw_tr = np.concatenate([np.ones(len(Xsal_tr)), np.zeros(len(Xrnd_tr))])
                    Xw_te = np.vstack([Xsal_te, Xrnd_te])
                    yw_te = np.concatenate([np.ones(len(Xsal_te)), np.zeros(len(Xrnd_te))])
                    metrics_acc[f]["within_c1_cls"].append(fit_eval_logreg(Xw_tr, yw_tr, Xw_te, yw_te))

                    # D2: Train a leak-free patient-class probe on RANDOM regions (Xr_tr, yr_tr),
                    # then score paired (salient CC, same-size random CC) in held-out C1 patients!
                    if len(np.unique(yr_tr)) == 2:
                        probe = Pipeline([
                            ("scaler", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=300, tol=1e-3, C=1.0, solver="lbfgs", random_state=0)),
                        ])
                        probe.fit(Xr_tr, yr_tr)
                        p_sal = probe.predict_proba(Xsal_te)[:, 1]
                        p_rnd = probe.predict_proba(Xrnd_te)[:, 1]
                        metrics_acc[f]["within_c1_probe_win"].append(float(np.mean(p_sal > p_rnd)))
                        metrics_acc[f]["within_c1_probe_delta"].append(float(np.mean(p_sal - p_rnd)))

                # E. Sample-level pooled salient regions (Supp Fig 5E right):
                def build_pooled(split_set, c1_dict, c0_dict):
                    Xp, yp = [], []
                    for s, y in zip(sids, y_sample):
                        if s not in split_set:
                            continue
                        ccs = c1_dict[s] if y == 1 else c0_dict[s]
                        if not ccs:
                            continue
                        all_idx = np.unique(np.concatenate(ccs))
                        Xp.append(graphs[s][f][all_idx].max(axis=0))
                        yp.append(y)
                    if not Xp:
                        return np.empty((0, graphs[sids[0]][f].shape[1])), np.array([])
                    return np.stack(Xp), np.array(yp)

                Xap_tr, yap_tr = build_pooled(tr_set, ccs_by_sid, c0_rand_ccs)
                Xap_te, yap_te = build_pooled(te_set, ccs_by_sid, c0_rand_ccs)
                metrics_acc[f]["asym_pooled"].append(fit_eval_logreg(Xap_tr, yap_tr, Xap_te, yap_te))

                Xsp_tr, ysp_tr = build_pooled(tr_set, ccs_by_sid, ccs_by_sid)
                Xsp_te, ysp_te = build_pooled(te_set, ccs_by_sid, ccs_by_sid)
                metrics_acc[f]["sym_pooled"].append(fit_eval_logreg(Xsp_tr, ysp_tr, Xsp_te, ysp_te))

                # Leaky split on fold 0 of each seed (for reference comparison with Step 3)
                if fold_i == 0:
                    Xa_all = np.vstack([Xa_tr, Xa_te])
                    ya_all = np.concatenate([ya_tr, ya_te])
                    metrics_acc[f]["asym_leaky"].append(eval_leaky_split(Xa_all, ya_all, seed))

    summary_rows = []
    filter_rows = []
    for f in ("emb", "raw"):
        m = metrics_acc[f]
        row = dict(
            name=name, idx=idx, K=K, r=r, alpha=alpha, tau=tau, rule=rule,
            n_nonzero=n_nonzero, feature=f,
            **comp_stats,
        )
        for key in (
            "asym_prosp", "sym_prosp", "matched_rand",
            "within_c1_cls", "within_c1_probe_win", "within_c1_probe_delta",
            "asym_pooled", "sym_pooled", "asym_leaky",
        ):
            vals = m[key]
            row[f"{key}_mean"] = float(np.nanmean(vals)) if vals else np.nan
            row[f"{key}_sd"] = float(np.nanstd(vals)) if vals else np.nan
        row["asym_minus_rand"] = row["asym_prosp_mean"] - row["matched_rand_mean"]
        summary_rows.append(row)

        for c in cutoffs:
            filter_rows.append(dict(
                name=name, idx=idx, K=K, r=r, rule=rule, feature=f, cutoff=f">{c}", cutoff_num=c,
                asym_mean=float(np.nanmean(m[f"asym_gt{c}"])), asym_sd=float(np.nanstd(m[f"asym_gt{c}"])),
                sym_mean=float(np.nanmean(m[f"sym_gt{c}"])), sym_sd=float(np.nanstd(m[f"sym_gt{c}"])),
                rand_mean=float(np.nanmean(m[f"rand_gt{c}"])), rand_sd=float(np.nanstd(m[f"rand_gt{c}"])),
            ))
        filter_rows.append(dict(
            name=name, idx=idx, K=K, r=r, rule=rule, feature=f, cutoff="pooled", cutoff_num=999999,
            asym_mean=float(np.nanmean(m["asym_pooled"])), asym_sd=float(np.nanstd(m["asym_pooled"])),
            sym_mean=float(np.nanmean(m["sym_pooled"])), sym_sd=float(np.nanstd(m["sym_pooled"])),
            rand_mean=np.nan, rand_sd=np.nan,
        ))

    emb_row = summary_rows[0]
    raw_row = summary_rows[1]
    print(
        f"  {name:22s} ({time.time()-t0:5.1f}s) | lift={comp_stats['lift']:+.3f} fAUC={comp_stats['frac_auroc']:.3f} "
        f"RP={comp_stats['c1_rp_median']:.3f} MRD={comp_stats['c1_mrd_median']:.2f} "
        f"nonempty={comp_stats['c1_frac_nonempty']:.2f} | "
        f"emb: asym={emb_row['asym_prosp_mean']:.3f} rand={emb_row['matched_rand_mean']:.3f} "
        f"sym={emb_row['sym_prosp_mean']:.3f} win={emb_row['within_c1_probe_win_mean']:.3f} | "
        f"raw: asym={raw_row['asym_prosp_mean']:.3f} rand={raw_row['matched_rand_mean']:.3f} "
        f"sym={raw_row['sym_prosp_mean']:.3f} win={raw_row['within_c1_probe_win_mean']:.3f}",
        flush=True,
    )
    return summary_rows, filter_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--smoke", action="store_true", help="quick check: 1 seed, 2 configs, 3 sizes")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(rvs.DEFAULT_LABEL_DICT, "rb") as f:
        label_dict = pickle.load(f)

    graphs = load_all_graphs(rvs.DEFAULT_GRAPHS_DIR, label_dict)
    sids = np.array(sorted(graphs.keys()))
    y_sample = np.array([graphs[s]["y"] for s in sids], dtype=int)
    print(f"Samples: {len(sids)} (class 0: {(y_sample==0).sum()}, class 1: {(y_sample==1).sum()})", flush=True)

    seeds = args.seeds[:1] if args.smoke else args.seeds
    sizes = [10, 100, 500] if args.smoke else [1, 5, 10, 25, 50, 100, 250, 500, 1000]
    configs = TARGET_CONFIGS[:2] if args.smoke else TARGET_CONFIGS

    # Part 1: Fix 5 size curve
    df_size = run_size_curve(graphs, sids, y_sample, seeds, sizes, n_per_sample=10)
    size_out = os.path.join(args.out_dir, "size_curve_leakfree.csv")
    df_size.to_csv(size_out, index=False)
    print(f"Saved {size_out}", flush=True)

    # Part 2: Pareto finalists + idx 41 (sign & otsu)
    print("\n=== Running Fixes 1 & 2 + score > 0 compactness across Pareto finalists ===", flush=True)
    summary_all, filter_all = [], []
    sum_out = os.path.join(args.out_dir, "pareto_compactness_and_region_eval.csv")
    filt_out = os.path.join(args.out_dir, "size_filter_curve_leakfree.csv")
    counts_cache = {}
    for name, idx, K, r, alpha, tau, rule in configs:
        if (K, r) not in counts_cache:
            counts_cache.clear()
            cp = os.path.join(COUNTS_CACHE_DIR, f"counts_k{K}_r{r}.pkl")
            counts_cache[(K, r)] = pd.read_pickle(cp)
        s_rows, f_rows = evaluate_config_leakfree(
            name, idx, K, r, alpha, tau, rule,
            graphs, sids, y_sample, seeds,
            counts_df=counts_cache[(K, r)],
        )
        summary_all.extend(s_rows)
        filter_all.extend(f_rows)
        pd.DataFrame(summary_all).to_csv(sum_out, index=False)
        pd.DataFrame(filter_all).to_csv(filt_out, index=False)

    # Part 3: Encoder + classifier cell-prob baselines
    prob_scores = {s: graphs[s]["cell_prob"] for s in sids if graphs[s]["cell_prob"] is not None}
    if len(prob_scores) == len(sids):
        for rule_tag, rule in (("cellprob_gt0.5", "prob>0.5"), ("cellprob_otsu", "otsu-raw")):
            s_rows, f_rows = evaluate_config_leakfree(
                rule_tag, -1, 0, 0, np.nan, np.nan, rule,
                graphs, sids, y_sample, seeds,
                counts_df=None, fixed_scores_by_sid=prob_scores,
            )
            summary_all.extend(s_rows)
            filter_all.extend(f_rows)
            pd.DataFrame(summary_all).to_csv(sum_out, index=False)
            pd.DataFrame(filter_all).to_csv(filt_out, index=False)

    print(f"\nSaved {sum_out}\nSaved {filt_out}", flush=True)
    print("\n=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
