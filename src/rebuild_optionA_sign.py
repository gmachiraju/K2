"""
Option A clean regeneration pipeline for the selected prospector (idx 41: K=12, r=5, alpha=1e10, tau=1)
with salience defined by score > 0 and all 12 cell groups characterized cleanly on sample-level splits.

Eliminates all legacy caveats of Step5/Step9/Step11:
  - Saliency rule: score > 0 (not per-sample Otsu, which forced salience on negative-score groups 1,3,8,9,10,11).
  - Group characterization (Figs. 4-5, Table 1, Supp Figs. 3, 4, 6): all 12 cell groups over ALL cells,
    annotated by mortality-active (groups 0, 2, 4, 5, 6, 7; ever score > 0) vs survival-leaning
    (groups 1, 3, 8, 9, 10, 11; 0 cells with score > 0).
  - Strict sample-level 80/20 split (fold 0 of StratifiedKFold(5, shuffle=True, random_state=42) over
    the 254 biopsies; 203 train / 51 held-out test biopsies), MinMaxScaler fit on training biopsies only,
    and fold-0 refit prospector kernel for binary score > 0 prediction (Supp Fig. 2B).

Writes all outputs to notebooks/spatial-bio/outputs/optionA_sign/ without touching legacy files.

Usage:
  python src/rebuild_optionA_sign.py
"""
import glob
import os
import pickle
import sys
import time
import warnings

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")
sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import ttest_ind_from_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

import fig_common as fc
import prospect_population as pp
import run_verifier_suite as rvs

warnings.filterwarnings("ignore")

OUT_DIR = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "optionA_sign")
COUNTS_PKL = os.path.join(rvs.DEFAULT_OUTPUTS_DIR, "prospect_neighbor_counts.pkl")
KMEANS_PATH = os.path.join(fc.HAZY_DATA, "kmeans_on_raw_final.obj")
FEATS_GRAPH = os.path.join(fc.HAZY_DATA, "for_ml", "for_prospect_final", "S3.obj")
MORPH_FEATS = ["AREA_CELL", "ECCENTRICITY", "MAJORAXISLENGTH", "MINORAXISLENGTH", "PERIMETER"]
ALPHA_DE, FC_THRESH = 0.05, np.log2(1.5)
COUPLING_MIN = 0.4


def _sample_id(path):
    return int(os.path.basename(path).split("_")[0].split(".")[0].lstrip("S"))


def load_dataset():
    t0 = time.time()
    with open(rvs.DEFAULT_LABEL_DICT, "rb") as f:
        label_dict = pickle.load(f)
    with open(KMEANS_PATH, "rb") as f:
        kmeans = pickle.load(f)
    with open(FEATS_GRAPH, "rb") as f:
        g_ref = pickle.load(f)
    feats = list(g_ref.nodes[0]["biomarker_expression"].keys()) + MORPH_FEATS
    assert len(feats) == 34, len(feats)

    counts = pd.read_pickle(COUNTS_PKL)
    assert pp._k_of_counts(counts) == 12
    sprites = pp.sprite_vectors(counts)
    sids_all = np.array(sorted(sprites.keys()))
    X_spr = np.stack([sprites[s] for s in sids_all])
    y_spr = np.array([int(label_dict[s]) for s in sids_all], dtype=int)

    # All-sample kernel (reproduces saved idx 41 model.B) + 5-fold sample-level fold-refit kernels
    B_all = pp.fit_inferential_kernel(X_spr, y_spr, 1e10, 1.0)
    score_saved = pp.cell_scores(counts, B_all)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(sids_all, y_spr))
    cell_sid_c = counts["sample_id"].to_numpy()
    score_ho = np.empty(len(counts), dtype=np.float64)
    B_fold0 = None
    for fi, (tr_i, te_i) in enumerate(folds):
        B_f = pp.fit_inferential_kernel(X_spr[tr_i], y_spr[tr_i], 1e10, 1.0)
        if fi == 0:
            B_fold0 = B_f
        m = np.isin(cell_sid_c, sids_all[te_i])
        score_ho[m] = pp.cell_scores(counts[m], B_f)
    # Also fold-0 kernel applied to ALL cells (for clean train/test binary salience task on fold 0!)
    score_f0 = pp.cell_scores(counts, B_fold0)

    score_df = pd.DataFrame({
        "sample_id": cell_sid_c,
        "node": counts["node"].to_numpy(),
        "concept_c": counts["concept"].to_numpy(),
        "score_saved": score_saved,
        "score_ho": score_ho,
        "score_f0": score_f0,
    })
    score_by_sid = {sid: sub.set_index("node") for sid, sub in score_df.groupby("sample_id", sort=False)}

    # Load all 254 graphs once: raw (34d), coords (2d), cell_type, group, cluster
    raw_list, xy_list = [], []
    sid_list, node_list, y_list, ct_list, grp_list, clu_list = [], [], [], [], [], []
    sc_sav_list, sc_ho_list, sc_f0_list = [], [], []
    for p in sorted(glob.glob(os.path.join(rvs.DEFAULT_GRAPHS_DIR, "*.obj"))):
        sid = _sample_id(p)
        if sid not in label_dict:
            continue
        with open(p, "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        a = G.nodes
        raw = np.stack([np.asarray(a[n]["raw"], dtype=np.float32) for n in nodes])
        xy = np.stack([np.asarray(a[n]["center_coord"], dtype=np.float32) for n in nodes])
        ct = np.array([int(a[n]["cell_type"]) for n in nodes], dtype=np.int16)
        grp = np.array([int(a[n]["concept"]) for n in nodes], dtype=np.int16)
        clu = kmeans.predict(raw.astype(kmeans.cluster_centers_.dtype)).astype(np.int16)

        sub = score_by_sid[sid].reindex(nodes)
        assert (sub["concept_c"].to_numpy() == grp).all(), f"concept mismatch S{sid}"

        n = len(nodes)
        raw_list.append(raw)
        xy_list.append(xy)
        sid_list.append(np.full(n, sid, dtype=np.int32))
        node_list.append(np.array(nodes))
        y_list.append(np.full(n, int(label_dict[sid]), dtype=np.int8))
        ct_list.append(ct)
        grp_list.append(grp)
        clu_list.append(clu)
        sc_sav_list.append(sub["score_saved"].to_numpy(dtype=np.float32))
        sc_ho_list.append(sub["score_ho"].to_numpy(dtype=np.float32))
        sc_f0_list.append(sub["score_f0"].to_numpy(dtype=np.float32))

    X_raw = np.vstack(raw_list)
    XY = np.vstack(xy_list)
    meta = pd.DataFrame({
        "sample_id": np.concatenate(sid_list),
        "node": np.concatenate(node_list),
        "label": np.concatenate(y_list),
        "cell_type": np.concatenate(ct_list),
        "group": np.concatenate(grp_list),
        "cluster": np.concatenate(clu_list),
        "score_saved": np.concatenate(sc_sav_list),
        "score_ho": np.concatenate(sc_ho_list),
        "score_f0": np.concatenate(sc_f0_list),
    })
    meta["sign_saved"] = meta["score_saved"] > 0
    meta["sign_ho"] = meta["score_ho"] > 0
    meta["sign_f0"] = meta["score_f0"] > 0

    tr_sids = set(sids_all[folds[0][0]].tolist())
    te_sids = set(sids_all[folds[0][1]].tolist())
    print(f"Loaded {len(meta):,} cells across {len(sids_all)} samples in {time.time()-t0:.1f}s "
          f"(fold-0 split: {len(tr_sids)} train / {len(te_sids)} test samples)", flush=True)
    return X_raw, XY, meta, feats, B_all, tr_sids, te_sids


def run_supp_fig2_salience(X_raw, meta, tr_mask, te_mask, X_tr_mm, X_te_mm):
    """Supp Fig 2A (cosine distances) & 2B (binary score > 0 classifiers, sample-level split)."""
    print("\n=== Step 1: Supp Fig 2 (cosine distance + binary score > 0 predictors) ===", flush=True)
    # Panel A: within-group vs within-cluster cosine distance (mean score>0 vs mean score<=0)
    # Plus all-12 group vs cohort-mean cosine distance
    sal = meta["sign_saved"].to_numpy()
    cos_rows = []
    for kind, col in (("group", "group"), ("cluster", "cluster")):
        vals = meta[col].to_numpy()
        for idx in range(12):
            m = vals == idx
            m1, m0 = m & sal, m & (~sal)
            d_sal = float(cosine(X_raw[m1].mean(0), X_raw[m0].mean(0))) if (m1.sum() >= 10 and m0.sum() >= 10) else np.nan
            d_rest = float(cosine(X_raw[m].mean(0), X_raw[~m].mean(0)))
            cos_rows.append(dict(kind=kind, id=idx, n_total=int(m.sum()), n_sign=int(m1.sum()),
                                 n_nonsign=int(m0.sum()), cos_sign_vs_nonsign=d_sal, cos_pop_vs_rest=d_rest))
    df_cos = pd.DataFrame(cos_rows)
    df_cos.to_csv(os.path.join(OUT_DIR, "salience_cosine_distances.csv"), index=False)
    print(df_cos.to_string(index=False), flush=True)

    # Panel B: predict fold-0 score > 0 vs score <= 0 on strict sample-level 80/20 split
    # Balance training set (up to 150k pos + 150k neg from train samples) so MLP/XGB/BLR train cleanly & fast
    y_tr_all = meta.loc[tr_mask, "sign_f0"].to_numpy().astype(int)
    y_te = meta.loc[te_mask, "sign_f0"].to_numpy().astype(int)
    rng = np.random.default_rng(42)
    pos_i = np.flatnonzero(y_tr_all == 1)
    neg_i = np.flatnonzero(y_tr_all == 0)
    n_bal = min(len(pos_i), len(neg_i), 150_000)
    sel_i = np.concatenate([rng.choice(pos_i, n_bal, replace=False), rng.choice(neg_i, n_bal, replace=False)])
    rng.shuffle(sel_i)
    Xb_tr, yb_tr = X_tr_mm[sel_i], y_tr_all[sel_i]
    yb_perm = rng.permutation(yb_tr)

    models = {
        "BLR": lambda: LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                                          max_iter=300, tol=1e-3, random_state=42),
        "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                         n_jobs=4, random_state=42, eval_metric="logloss"),
        "MLP": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=30, early_stopping=True,
                                     batch_size=512, random_state=42),
    }
    roc_data = {}
    roc_summary = []
    blr_real = None
    for mname, fn in models.items():
        for perm_tag, yfit in (("real", yb_tr), ("permuted", yb_perm)):
            t0 = time.time()
            clf = fn()
            clf.fit(Xb_tr, yfit)
            prob = clf.predict_proba(X_te_mm)[:, 1]
            auc = float(roc_auc_score(y_te, prob))
            fpr, tpr, _ = roc_curve(y_te, prob)
            # Downsample ROC curve to 500 points for compact storage
            idx_s = np.linspace(0, len(fpr) - 1, min(500, len(fpr))).astype(int)
            roc_data[(mname, perm_tag)] = dict(fpr=fpr[idx_s], tpr=tpr[idx_s], auroc=auc)
            roc_summary.append(dict(model=mname, label_type=perm_tag, auroc=auc,
                                    n_train=len(Xb_tr), n_test=len(X_te_mm), test_pos_rate=float(y_te.mean())))
            print(f"  {mname:8s} ({perm_tag:8s}): held-out sample AUROC = {auc:.4f} ({time.time()-t0:.1f}s)", flush=True)
            if mname == "BLR" and perm_tag == "real":
                blr_real = clf

    with open(os.path.join(OUT_DIR, "salience_binary_roc.pkl"), "wb") as f:
        pickle.dump(roc_data, f)
    pd.DataFrame(roc_summary).to_csv(os.path.join(OUT_DIR, "salience_binary_roc_summary.csv"), index=False)
    with open(os.path.join(OUT_DIR, "blr_sign_model.pkl"), "wb") as f:
        pickle.dump(blr_real, f)
    return blr_real


def run_ovr_12groups(X_tr_mm, y_tr_g, X_te_mm, y_te_g, feats):
    """Step 2: 12-way One-vs-Rest ElasticNet over ALL 12 cell groups (sample-level split)."""
    print("\n=== Step 2: 12-way One-vs-Rest ElasticNet (all 12 groups, sample-level split) ===", flush=True)
    t0 = time.time()
    base = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                              max_iter=300, tol=1e-3, random_state=6)
    ovr = OneVsRestClassifier(base, n_jobs=4)
    ovr.fit(X_tr_mm, y_tr_g)
    print(f"  Fitted 12-way OvR in {time.time()-t0:.1f}s", flush=True)

    prob_te = ovr.predict_proba(X_te_mm)
    pred_te = ovr.classes_[np.argmax(prob_te, axis=1)]
    acc = float(accuracy_score(y_te_g, pred_te))
    bacc = float(balanced_accuracy_score(y_te_g, pred_te))
    mf1 = float(f1_score(y_te_g, pred_te, average="macro"))
    print(f"  Held-out test (51 biopsies, {len(y_te_g):,} cells): acc={acc:.4f}, bal_acc={bacc:.4f}, macro_F1={mf1:.4f}",
          flush=True)

    metric_rows = [dict(group="ALL", n_train=len(y_tr_g), n_test=len(y_te_g),
                        accuracy=acc, balanced_accuracy=bacc, macro_f1=mf1, ovr_auroc=np.nan)]
    betas = np.zeros((12, len(feats)), dtype=np.float64)
    for i, g in enumerate(ovr.classes_):
        betas[g] = ovr.estimators_[i].coef_[0]
        yt_bin = (y_te_g == g).astype(int)
        g_auc = float(roc_auc_score(yt_bin, prob_te[:, i])) if yt_bin.sum() > 0 else np.nan
        metric_rows.append(dict(
            group=int(g), n_train=int((y_tr_g == g).sum()), n_test=int(yt_bin.sum()),
            accuracy=float((pred_te[yt_bin == 1] == g).mean()) if yt_bin.sum() > 0 else np.nan,
            balanced_accuracy=np.nan, macro_f1=np.nan, ovr_auroc=g_auc,
        ))
        print(f"    Group {g:2d}: n_tr={int((y_tr_g==g).sum()):7,d}, n_te={int(yt_bin.sum()):6,d}, OvR AUROC={g_auc:.4f}",
              flush=True)

    df_betas = pd.DataFrame(betas, index=[f"Group {g}" for g in range(12)], columns=feats)
    df_betas.to_csv(os.path.join(OUT_DIR, "betas_12groups.csv"))
    pd.DataFrame(metric_rows).to_csv(os.path.join(OUT_DIR, "ovr_12groups_metrics.csv"), index=False)
    with open(os.path.join(OUT_DIR, "ovr_12groups_model.pkl"), "wb") as f:
        pickle.dump(ovr, f)
    return ovr, df_betas


def run_volcano_12groups(X_raw, meta, feats):
    """Step 3: Exact Welch t-test + BH-FDR differential expression for all 12 groups (group g vs all other cells)."""
    print("\n=== Step 3: Differential expression (all 12 groups + global score > 0) ===", flush=True)
    grp = meta["group"].to_numpy()
    rows = []
    for g in range(12):
        m1 = grp == g
        m0 = ~m1
        n1, n0 = int(m1.sum()), int(m0.sum())
        mean1, std1 = X_raw[m1].mean(0), X_raw[m1].std(0, ddof=1)
        mean0, std0 = X_raw[m0].mean(0), X_raw[m0].std(0, ddof=1)
        log2fc = np.log2((mean1 + 1e-12) / (mean0 + 1e-12))
        _, p = ttest_ind_from_stats(mean1, std1, n1, mean0, std0, n0, equal_var=False)
        _, p_adj, _, _ = multipletests(p, alpha=ALPHA_DE, method="fdr_bh")
        sig = (p_adj < ALPHA_DE) & (np.abs(log2fc) >= FC_THRESH)
        for j, f in enumerate(feats):
            rows.append(dict(group=g, feature=f, n_case=n1, n_ctrl=n0,
                             log2fc=float(log2fc[j]), p=float(p[j]), p_adj=float(p_adj[j]), sig=bool(sig[j])))
        print(f"  Group {g:2d} (n={n1:7,d}): {int(sig.sum()):2d} sig features", flush=True)
    df_vol = pd.DataFrame(rows)
    df_vol.to_csv(os.path.join(OUT_DIR, "volcano_12groups.csv"), index=False)

    # Global score > 0 vs score <= 0
    sal = meta["sign_saved"].to_numpy()
    m1, m0 = sal, ~sal
    n1, n0 = int(m1.sum()), int(m0.sum())
    mean1, std1 = X_raw[m1].mean(0), X_raw[m1].std(0, ddof=1)
    mean0, std0 = X_raw[m0].mean(0), X_raw[m0].std(0, ddof=1)
    log2fc = np.log2((mean1 + 1e-12) / (mean0 + 1e-12))
    _, p = ttest_ind_from_stats(mean1, std1, n1, mean0, std0, n0, equal_var=False)
    _, p_adj, _, _ = multipletests(p, alpha=ALPHA_DE, method="fdr_bh")
    sig = (p_adj < ALPHA_DE) & (np.abs(log2fc) >= FC_THRESH)
    df_gvol = pd.DataFrame([
        dict(feature=f, n_case=n1, n_ctrl=n0, log2fc=float(log2fc[j]), p=float(p[j]),
             p_adj=float(p_adj[j]), sig=bool(sig[j])) for j, f in enumerate(feats)
    ])
    df_gvol.to_csv(os.path.join(OUT_DIR, "volcano_global_sign.csv"), index=False)
    print(f"  Global score > 0 vs <= 0 (n={n1:,} vs {n0:,}): {int(sig.sum())} sig features", flush=True)
    return df_vol


def hexbin_ids(xy, gridsize=30):
    """Fast rectangular-approx / axial hexbin cell grouping matching matplotlib hexbin resolution."""
    x, y = xy[:, 0], xy[:, 1]
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    dx = max((xmax - xmin) / gridsize, 1e-9)
    dy = max((ymax - ymin) / gridsize, 1e-9)
    ix = np.clip(np.floor((x - xmin) / dx).astype(np.int32), 0, gridsize)
    iy = np.clip(np.floor((y - ymin) / dy).astype(np.int32), 0, gridsize)
    return ix * (gridsize + 2) + iy


def run_spatial_coupling(X_all_mm, XY, meta, ovr, blr_sign, feats):
    """Step 4: Per-biopsy spatial hexbin Pearson r between predicted group probabilities and features."""
    print("\n=== Step 4: Spatial coupling across all 254 biopsies ===", flush=True)
    t0 = time.time()
    prob_12 = ovr.predict_proba(X_all_mm)  # (N, 12)
    prob_ns = blr_sign.predict_proba(X_all_mm)[:, 0:1]  # P(score <= 0) as non-salient reference row
    P_all = np.hstack([prob_12, prob_ns])  # (N, 13)
    row_names = [f"Prob_{g}" for g in range(12)] + ["Prob_nonsalient"]

    sids = meta["sample_id"].to_numpy()
    uniq_sids = np.unique(sids)
    mats = []
    for sid in uniq_sids:
        m = sids == sid
        bids = hexbin_ids(XY[m], gridsize=30)
        uniq_b, inv = np.unique(bids, return_inverse=True)
        nb = len(uniq_b)
        if nb < 3:
            continue
        cnt = np.bincount(inv, minlength=nb).astype(np.float64)[:, None]
        Pm = np.zeros((nb, 13), dtype=np.float64)
        Xm = np.zeros((nb, len(feats)), dtype=np.float64)
        np.add.at(Pm, inv, P_all[m])
        np.add.at(Xm, inv, X_all_mm[m])
        Pm /= cnt
        Xm /= cnt
        # Pearson correlation between every row of Pm and every col of Xm
        Pc = Pm - Pm.mean(0, keepdims=True)
        Xc = Xm - Xm.mean(0, keepdims=True)
        P_norm = np.sqrt((Pc ** 2).sum(0, keepdims=True))
        X_norm = np.sqrt((Xc ** 2).sum(0, keepdims=True))
        denom = P_norm.T @ X_norm
        R = np.where(denom > 1e-12, (Pc.T @ Xc) / np.where(denom > 1e-12, denom, 1.0), 0.0)
        mats.append(R)

    stack = np.stack(mats)
    mean_df = pd.DataFrame(stack.mean(0), index=row_names, columns=feats)
    std_df = pd.DataFrame(stack.std(0), index=row_names, columns=feats)
    mean_df.to_csv(os.path.join(OUT_DIR, "coupling_mean.csv"))
    std_df.to_csv(os.path.join(OUT_DIR, "coupling_std.csv"))
    np.savez_compressed(os.path.join(OUT_DIR, "coupling_per_sample.npz"),
                        stack=stack, sids=uniq_sids, rows=np.array(row_names), cols=np.array(feats))
    print(f"  Computed coupling over {len(mats)} biopsies in {time.time()-t0:.1f}s "
          f"({int((std_df.to_numpy() > 0.3).sum())}/{std_df.size} entries with s.d. > 0.3)", flush=True)
    return mean_df, std_df


def run_aic_sufficiency(X_tr_mm, y_tr_g, y_tr_sign, ovr, blr_sign, feats):
    """Step 5: AIC-vs-k feature sufficiency curves for all 12 groups + non-salient (|beta| mass ordering)."""
    print("\n=== Step 5: AIC feature sufficiency curves (all 12 groups + non-salient) ===", flush=True)
    from feature_shortlist import elbow_k

    t0 = time.time()
    # Subsample 250k cells from training biopsies (stratified by group) for fast, exact AIC curves
    rng = np.random.default_rng(42)
    n_sub = min(len(X_tr_mm), 250_000)
    idx_sub = rng.choice(len(X_tr_mm), size=n_sub, replace=False)
    Xs = X_tr_mm[idx_sub]
    yg_s = y_tr_g[idx_sub]
    ys_s = y_tr_sign[idx_sub]

    thresholds = [0.2, 0.3, 0.4] + list(np.linspace(0.5, 0.9, 5)) + list(np.linspace(0.91, 1.0, 10))
    aic_all = {}
    elbow_rows = []

    targets = [(g, ovr.estimators_[g].coef_[0], (yg_s == g).astype(int)) for g in range(12)]
    targets.append((-1, blr_sign.coef_[0], (ys_s == 0).astype(int)))

    for g, coef, y_bin in targets:
        abs_c = np.abs(coef)
        order = np.argsort(-abs_c)
        cum = np.cumsum(abs_c[order]) / max(abs_c.sum(), 1e-12)
        res = []
        cache_k = {}
        for thr in thresholds:
            k_n = int(np.searchsorted(cum, thr, side="left")) + 1
            k_n = min(k_n, len(feats))
            if k_n not in cache_k:
                cols = order[:k_n]
                clf = LogisticRegression(max_iter=300, tol=1e-3, solver="lbfgs", random_state=0)
                clf.fit(Xs[:, cols], y_bin)
                prob = clf.predict_proba(Xs[:, cols])
                ll = -log_loss(y_bin, prob, normalize=False)
                cache_k[k_n] = float(2 * (k_n + 1) - 2 * ll)
            res.append({"threshold": float(thr), "k": int(k_n), "aic": cache_k[k_n]})
        aic_all[g] = res
        k_sel, agg = elbow_k(res)
        elbow_rows.append(dict(group=g, aic_k=k_sel, k_min=agg[0]["k"], k_max=agg[-1]["k"]))
        print(f"  Group {g:2d}: k range {agg[0]['k']}-{agg[-1]['k']}, elbow k = {k_sel}", flush=True)

    with open(os.path.join(OUT_DIR, "aic_12groups.pkl"), "wb") as f:
        pickle.dump(aic_all, f)
    df_el = pd.DataFrame(elbow_rows)
    df_el.to_csv(os.path.join(OUT_DIR, "aic_elbows.csv"), index=False)
    print(f"  AIC curves completed in {time.time()-t0:.1f}s", flush=True)
    return aic_all, df_el


def run_shortlists(df_betas, df_vol, coup_mean, df_el, meta, B_all, feats):
    """Step 6: 3-vote per-group short-lists (Table 1 & Supp Fig 4)."""
    print("\n=== Step 6: Per-group short-lists (3-vote rule) ===", flush=True)
    aic_k_map = dict(zip(df_el["group"], df_el["aic_k"]))
    sw = pp.sprite_weights(B_all)
    rows, vote_rows = [], []

    for g in range(12):
        sub_m = meta[meta["group"] == g]
        n_cells = len(sub_m)
        epi_frac = float((sub_m["cell_type"] == 1).mean())
        n_sign_all = int(sub_m["sign_saved"].sum())
        n_sign_c1 = int(sub_m.loc[sub_m["label"] == 1, "sign_saved"].sum())
        pct_sign_c1 = float(sub_m.loc[sub_m["label"] == 1, "sign_saved"].mean())
        mean_sc = float(sub_m["score_saved"].mean())

        k = int(aic_k_map[g]) if pd.notna(aic_k_map.get(g)) else 8
        beta = df_betas.loc[f"Group {g}", feats].to_numpy()
        vg = df_vol[df_vol["group"] == g].set_index("feature").reindex(feats)
        coup = coup_mean.loc[f"Prob_{g}", feats].to_numpy()

        vb = np.zeros(len(feats))
        top = np.argsort(-np.abs(beta))[:k]
        vb[top] = np.sign(beta[top])
        vv = np.where(vg["sig"].to_numpy(), np.sign(vg["log2fc"].to_numpy()), 0)
        vc = np.where(np.abs(coup) >= COUPLING_MIN, np.sign(coup), 0)
        v = np.stack([vb, vv, vc])

        for j, f in enumerate(feats):
            vote_rows.append(dict(
                group=g, feature=f,
                v_beta=int(vb[j]), v_volcano=int(vv[j]), v_coupling=int(vc[j]),
                n_up=int((v[:, j] == 1).sum()), n_down=int((v[:, j] == -1).sum()),
            ))

        up_f = [f for j, f in enumerate(feats) if (v[:, j] == 1).sum() >= 2]
        dn_f = [f for j, f in enumerate(feats) if (v[:, j] == -1).sum() >= 2]
        conf_f = [f for j, f in enumerate(feats) if (v[:, j] == 1).any() and (v[:, j] == -1).any()]
        rows.append(dict(
            group=g, k=k, n_cells=n_cells, epithelial_frac=epi_frac,
            sign_active=bool(n_sign_all > 0), sign_n_all=n_sign_all, sign_n_c1=n_sign_c1,
            sign_pct_c1=pct_sign_c1, mean_score=mean_sc, sprite_weight=float(sw[g]),
            up=";".join(up_f), down=";".join(dn_f), conflict=";".join(conf_f),
        ))
        tag = "MORTALITY(score>0)" if n_sign_all > 0 else "SURVIVAL(score<=0)"
        print(f"  Group {g:2d} [{tag:18s}] epi={epi_frac:4.0%} n={n_cells:7,d} sign_c1={pct_sign_c1:4.0%} k={k:2d} | "
              f"UP: {', '.join(up_f) or '-'} | DOWN: {', '.join(dn_f) or '-'}", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "group_shortlist_optionA.csv"), index=False)
    pd.DataFrame(vote_rows).to_csv(os.path.join(OUT_DIR, "group_shortlist_votes_optionA.csv"), index=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    X_raw, XY, meta, feats, B_all, tr_sids, te_sids = load_dataset()
    meta.to_pickle(os.path.join(OUT_DIR, "cell_salience_table.pkl"))

    tr_mask = meta["sample_id"].isin(tr_sids).to_numpy()
    te_mask = meta["sample_id"].isin(te_sids).to_numpy()
    scaler = MinMaxScaler()
    X_tr_mm = scaler.fit_transform(X_raw[tr_mask]).astype(np.float32)
    X_te_mm = scaler.transform(X_raw[te_mask]).astype(np.float32)
    X_all_mm = scaler.transform(X_raw).astype(np.float32)
    with open(os.path.join(OUT_DIR, "minmax_scaler_fold0.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    blr_sign = run_supp_fig2_salience(X_raw, meta, tr_mask, te_mask, X_tr_mm, X_te_mm)
    ovr, df_betas = run_ovr_12groups(
        X_tr_mm, meta.loc[tr_mask, "group"].to_numpy(),
        X_te_mm, meta.loc[te_mask, "group"].to_numpy(), feats,
    )
    df_vol = run_volcano_12groups(X_raw, meta, feats)
    coup_mean, _ = run_spatial_coupling(X_all_mm, XY, meta, ovr, blr_sign, feats)
    _, df_el = run_aic_sufficiency(
        X_tr_mm, meta.loc[tr_mask, "group"].to_numpy(),
        meta.loc[tr_mask, "sign_f0"].to_numpy().astype(int),
        ovr, blr_sign, feats,
    )
    run_shortlists(df_betas, df_vol, coup_mean, df_el, meta, B_all, feats)
    print("\n=== OPTION A PIPELINE DONE ===", flush=True)


if __name__ == "__main__":
    main()
