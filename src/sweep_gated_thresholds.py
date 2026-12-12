"""
Comprehensive sweep of symmetric score > 0 + Otsu / threshold filtration rules on idx 41 (K=12, r=5):
  - Full 5-fold sample-level held-out specificity & compactness:
      c0, c1, c1/c0, prec, lift, fAUC, c1_RP, MRD, nonempty, in_cc_gt10, active_groups
  - Fold-0 strict sample-level 80/20 distillation (203 train / 51 unseen test biopsies):
      (a) Single-cell 34d raw features (BLR, XGBoost, MLP)
      (b) Local-context 68d: [cell 34d, 1-hop mean 34d] (BLR, XGBoost, MLP)
      (c) Local-context 68d: [cell 34d, 5-hop smoothed 34d] (BLR, XGBoost, MLP)

Writes outputs/optionA_sign/gated_threshold_sweep_{part1,part2}.csv.
"""
import glob
import os
import pickle
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

import prospect_population as pp
import run_verifier_suite as rvs

warnings.filterwarnings("ignore")

OPT_DIR = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "optionA_sign")
COUNTS_PKL = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "prospect_neighbor_counts.pkl")


def threshold_otsu(arr, nbins=256):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size < 2 or arr.max() <= arr.min():
        return float(arr.max()) if arr.size else 0.0
    hist, bin_edges = np.histogram(arr, bins=nbins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * bin_centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(bin_centers[int(np.argmax(var_between))])


def connected_components_from_mask(adj, mask):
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
        ccs.append(len(comp))
    return ccs


def apply_rule(rule_name, scores, sids, train_mask_for_global=None):
    out = np.zeros(len(scores), dtype=bool)
    if rule_name == "score>0":
        return scores > 0.0, 0.0
    if rule_name.startswith("score>"):
        t = float(rule_name.split(">")[1])
        return scores > t, t
    if rule_name == "sign&otsu-sample":
        for sid in np.unique(sids):
            m = sids == sid
            s = scores[m]
            lo, hi = s.min(), s.max()
            if hi > lo:
                r = (s - lo) / (hi - lo)
                out[m] = (s > 0.0) & (r > threshold_otsu(r))
        return out, np.nan
    if rule_name == "pos-otsu-sample":
        for sid in np.unique(sids):
            m = sids == sid
            s = scores[m]
            pos = s[s > 0.0]
            if pos.size >= 2 and pos.max() > pos.min():
                t = threshold_otsu(pos)
                out[m] = s > t
            elif pos.size > 0:
                out[m] = s > 0.0
        return out, np.nan
    if rule_name == "pos-otsu-global":
        tr_s = scores[train_mask_for_global] if train_mask_for_global is not None else scores
        pos = tr_s[tr_s > 0.0]
        t = threshold_otsu(pos)
        return scores > t, t
    raise ValueError(rule_name)


def load_graphs_and_context(meta):
    t0 = time.time()
    adj_by_sid = {}
    x0_list, x1_list, x5_list = [], [], []
    sid_order = meta["sample_id"].unique()
    meta_sids = meta["sample_id"].to_numpy()
    meta_nodes = meta["node"].to_numpy()
    cursor = 0
    path_by_sid = {}
    for p in sorted(glob.glob(os.path.join(rvs.DEFAULT_GRAPHS_DIR, "*.obj"))):
        sid = int(os.path.basename(p).split("_")[0].split(".")[0].lstrip("S"))
        path_by_sid[sid] = p

    for sid in sid_order:
        with open(path_by_sid[sid], "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        n = len(nodes)
        assert (meta_sids[cursor:cursor + n] == sid).all(), f"Non-contiguous sample_id {sid}"
        assert np.array_equal(meta_nodes[cursor:cursor + n], np.asarray(nodes)), f"Node order mismatch for {sid}"
        cursor += n
        n2i = {u: i for i, u in enumerate(nodes)}
        adj = [[] for _ in range(n)]
        rows, cols = list(range(n)), list(range(n))
        for u, v in G.edges():
            iu, iv = n2i[u], n2i[v]
            if iu != iv:
                adj[iu].append(iv); adj[iv].append(iu)
                rows.extend([iu, iv]); cols.extend([iv, iu])
        adj_by_sid[sid] = [np.array(nb, dtype=np.int32) for nb in adj]

        X = np.stack([np.asarray(G.nodes[u]["raw"], dtype=np.float32) for u in nodes])
        A = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        deg = np.asarray(A.sum(axis=1)).ravel()
        P = sparse.diags(1.0 / np.maximum(deg, 1.0)) @ A
        X1 = P @ X
        X5 = P @ (P @ (P @ (P @ X1)))
        x0_list.append(X)
        x1_list.append(X1.astype(np.float32))
        x5_list.append(X5.astype(np.float32))

    X0 = np.vstack(x0_list)
    X1 = np.vstack(x1_list)
    X5 = np.vstack(x5_list)
    print(f"Loaded 254 graphs + 1-hop & 5-hop neighbor means in {time.time()-t0:.1f}s", flush=True)
    return adj_by_sid, X0, X1, X5


def eval_distillers(X_feat, y_bin, tr_mask, te_mask, rng):
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_feat[tr_mask]).astype(np.float32)
    X_te = scaler.transform(X_feat[te_mask]).astype(np.float32)
    y_tr_all = y_bin[tr_mask].astype(int)
    y_te = y_bin[te_mask].astype(int)
    if y_te.sum() < 10 or (y_te == 0).sum() < 10:
        return dict(BLR=np.nan, XGB=np.nan, MLP=np.nan)
    pos_i = np.flatnonzero(y_tr_all == 1)
    neg_i = np.flatnonzero(y_tr_all == 0)
    n_bal = min(len(pos_i), len(neg_i), 100_000)
    sel_i = np.concatenate([rng.choice(pos_i, n_bal, replace=False), rng.choice(neg_i, n_bal, replace=False)])
    rng.shuffle(sel_i)
    Xb, yb = X_tr[sel_i], y_tr_all[sel_i]
    res = {}
    for mname, clf in [
        ("BLR", LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, max_iter=200, tol=1e-3, random_state=42)),
        ("XGB", XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=42, eval_metric="logloss")),
        ("MLP", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=25, early_stopping=True, batch_size=512, random_state=42)),
    ]:
        clf.fit(Xb, yb)
        res[mname] = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
    return res


def main():
    meta = pd.read_pickle(os.path.join(OPT_DIR, "cell_salience_table.pkl"))
    adj_by_sid, X0, X1, X5 = load_graphs_and_context(meta)

    sids = meta["sample_id"].to_numpy()
    labels = meta["label"].to_numpy()
    groups = meta["group"].to_numpy()
    uniq_sids = np.array(sorted(np.unique(sids)))
    y_samp = np.array([int(meta.loc[meta["sample_id"] == s, "label"].iloc[0]) for s in uniq_sids])
    base = float((labels == 1).mean())

    counts = pd.read_pickle(COUNTS_PKL)
    sprites = pp.sprite_vectors(counts)
    X_spr = np.stack([sprites[s] for s in uniq_sids])
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(uniq_sids, y_samp))

    counts_key = counts.set_index(["sample_id", "node"])
    meta_idx = pd.MultiIndex.from_arrays([meta["sample_id"], meta["node"]])
    counts_aligned = counts_key.reindex(meta_idx).reset_index()
    assert (counts_aligned["concept"].to_numpy() == groups).all()

    fold_scores_all = []
    for tr_i, _ in folds:
        B_f = pp.fit_inferential_kernel(X_spr[tr_i], y_samp[tr_i], 1e10, 1.0)
        fold_scores_all.append(pp.cell_scores(counts_aligned, B_f))

    tr0_mask = np.isin(sids, uniq_sids[folds[0][0]])
    te0_mask = np.isin(sids, uniq_sids[folds[0][1]])
    score_f0 = fold_scores_all[0]

    X_cell = X0
    X_ctx1 = np.hstack([X0, X1])
    X_ctx5 = np.hstack([X0, X5])

    rules = [
        "score>0",
        "sign&otsu-sample",
        "pos-otsu-sample",
        "pos-otsu-global",
        "score>10",
        "score>20",
        "score>40",
        "score>60",
    ]

    p1_rows, p2_rows = [], []
    for rule in rules:
        ho_flag = np.zeros(len(meta), dtype=bool)
        thrs = []
        for fi, (tr_i, te_i) in enumerate(folds):
            tr_m = np.isin(sids, uniq_sids[tr_i])
            te_m = np.isin(sids, uniq_sids[te_i])
            fl_all, thr = apply_rule(rule, fold_scores_all[fi], sids, train_mask_for_global=tr_m)
            ho_flag[te_m] = fl_all[te_m]
            thrs.append(thr)
        c0 = float(ho_flag[labels == 0].mean())
        c1 = float(ho_flag[labels == 1].mean())
        prec = float((labels[ho_flag] == 1).mean()) if ho_flag.sum() else np.nan
        lift = prec - base
        fracs = pd.Series(ho_flag).groupby(sids).mean().reindex(uniq_sids).to_numpy()
        fauc = float(roc_auc_score(y_samp, fracs))

        c1_rps, c1_mrds = [], []
        gt10_cells, tot_cells = 0, 0
        for sid, y in zip(uniq_sids, y_samp):
            if y != 1:
                continue
            fl_s = ho_flag[sids == sid]
            c1_rps.append(float(fl_s.mean()))
            szs = connected_components_from_mask(adj_by_sid[sid], fl_s)
            c1_mrds.append(len(szs) / float(np.mean(szs)) if szs else np.nan)
            gt10_cells += sum(z for z in szs if z > 10)
            tot_cells += sum(szs)
        g_counts = np.bincount(groups[ho_flag], minlength=12)
        g_act = ",".join(str(g) for g in range(12) if g_counts[g] / max(ho_flag.sum(), 1) >= 0.01)
        p1_rows.append(dict(
            rule=rule, thr=float(np.nanmean(thrs)) if np.any(~np.isnan(thrs)) else np.nan,
            c0=round(c0, 3), c1=round(c1, 3), c1_c0_ratio=round(c1 / max(c0, 1e-9), 2),
            prec=round(prec, 3), lift=round(lift, 3), fAUC=round(fauc, 3),
            c1_RP=round(float(np.median(c1_rps)), 3),
            MRD=round(float(np.nanmedian(c1_mrds)), 2),
            nonempty=round(float(np.mean([r > 0 for r in c1_rps])), 2),
            in_cc_gt10=round(gt10_cells / max(tot_cells, 1), 2),
            active_groups=g_act,
        ))

    rng = np.random.default_rng(42)
    for rule in rules:
        y_f0, _ = apply_rule(rule, score_f0, sids, train_mask_for_global=tr0_mask)
        r0 = eval_distillers(X_cell, y_f0, tr0_mask, te0_mask, rng)
        r1 = eval_distillers(X_ctx1, y_f0, tr0_mask, te0_mask, rng)
        r5 = eval_distillers(X_ctx5, y_f0, tr0_mask, te0_mask, rng)
        p2_rows.append(dict(
            rule=rule, pos_te=round(float(y_f0[te0_mask].mean()), 3),
            cell34_BLR=round(r0["BLR"], 3), cell34_XGB=round(r0["XGB"], 3), cell34_MLP=round(r0["MLP"], 3),
            hop1_BLR=round(r1["BLR"], 3), hop1_XGB=round(r1["XGB"], 3), hop1_MLP=round(r1["MLP"], 3),
            hop5_BLR=round(r5["BLR"], 3), hop5_XGB=round(r5["XGB"], 3), hop5_MLP=round(r5["MLP"], 3),
        ))

    pd.DataFrame(p1_rows).to_csv(os.path.join(OPT_DIR, "gated_threshold_sweep_part1.csv"), index=False)
    pd.DataFrame(p2_rows).to_csv(os.path.join(OPT_DIR, "gated_threshold_sweep_part2.csv"), index=False)
    print("Saved gated_threshold_sweep_{part1,part2}.csv to", OPT_DIR)


if __name__ == "__main__":
    main()
