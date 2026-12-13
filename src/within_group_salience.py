"""
Within-group salience characterization for the 6 mortality-active groups (0, 2, 4, 5, 6, 7).

On the exact Option A strict sample-level 80/20 split (fold 0: 203 train / 51 unseen test biopsies;
training-only MinMax scaler from outputs/optionA_sign/minmax_scaler_fold0.pkl), fits a binary
ElasticNet classifier (l1_ratio=0.5, C=1.0) inside each mortality-active group g predicting
salient (score > 0) versus non-salient (score <= 0) members of group g.

Also computes:
  - Per-biopsy spatial hexbin Pearson coupling (30x30 grid, all 254 biopsies) between predicted
    within-group salience probability P(score > 0 | group g) and MinMax-scaled features.
  - Within-group differential expression (Welch t-test + BH-FDR) for score > 0 vs score <= 0.
  - Exact overlap with Table 1 per-group short-lists (for bolding salience-enriched features).

Saves outputs to notebooks/spatial-bio/outputs/optionA_sign/:
  - within_group_salience_betas.csv
  - within_group_salience_metrics.csv
  - within_group_salience_coupling_mean.csv / _std.csv
  - within_group_salience_de.csv
  - within_group_salience_models.pkl

Usage:
  python src/within_group_salience.py
"""
import glob
import os
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_ind_from_stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

import fig_common as fc
from rebuild_optionA_sign import hexbin_ids

OPT_DIR = os.path.join(fc.OUT, "optionA_sign")
ACTIVE_GROUPS = [0, 2, 4, 5, 6, 7]


def main():
    t0 = time.time()
    meta = pd.read_pickle(os.path.join(OPT_DIR, "cell_salience_table.pkl"))
    betas_all = pd.read_csv(os.path.join(OPT_DIR, "betas_12groups.csv"), index_col=0)
    feats = list(betas_all.columns)
    sl_df = pd.read_csv(os.path.join(OPT_DIR, "group_shortlist_optionA.csv"))

    with open(os.path.join(OPT_DIR, "minmax_scaler_fold0.pkl"), "rb") as f:
        scaler = pickle.load(f)

    sids_all = np.array(sorted(meta["sample_id"].unique()))
    y_samp = np.array([int(meta.loc[meta["sample_id"] == s, "label"].iloc[0]) for s in sids_all])
    tr_i, te_i = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(sids_all, y_samp))
    tr_sids = set(sids_all[tr_i].tolist())
    te_sids = set(sids_all[te_i].tolist())

    X_list, xy_list, sid_list, grp_list, sav_list = [], [], [], [], []
    meta_by_sid = {s: sub for s, sub in meta.groupby("sample_id", sort=False)}
    for p in sorted(glob.glob(os.path.join(fc.GRAPHS_DIR, "*.obj"))):
        sid = fc.sample_id(p)
        if sid not in meta_by_sid:
            continue
        with open(p, "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        sub = meta_by_sid[sid].set_index("node").reindex(nodes)
        X_list.append(np.stack([np.asarray(G.nodes[n]["raw"], dtype=np.float32) for n in nodes]))
        xy_list.append(np.stack([np.asarray(G.nodes[n]["center_coord"], dtype=np.float32) for n in nodes]))
        sid_list.append(np.full(len(nodes), sid, dtype=np.int32))
        grp_list.append(sub["group"].to_numpy(dtype=np.int16))
        sav_list.append(sub["sign_saved"].to_numpy(dtype=bool))

    X_raw = np.vstack(X_list)
    XY = np.vstack(xy_list)
    X_mm = scaler.transform(X_raw).astype(np.float32)
    sids = np.concatenate(sid_list)
    groups = np.concatenate(grp_list)
    sal = np.concatenate(sav_list)
    tr_m = np.isin(sids, list(tr_sids))
    te_m = np.isin(sids, list(te_sids))
    print(f"Loaded {len(sids):,} cells across {len(sids_all)} biopsies in {time.time()-t0:.1f}s", flush=True)

    # 1. Fit within-group ElasticNet (score > 0 vs score <= 0 inside each active group)
    def fit_g(g):
        m_tr = tr_m & (groups == g)
        m_te = te_m & (groups == g)
        y_tr = sal[m_tr].astype(int)
        y_te = sal[m_te].astype(int)
        clf = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
            max_iter=300, tol=1e-3, random_state=6,
        )
        clf.fit(X_mm[m_tr], y_tr)
        auc = float(roc_auc_score(y_te, clf.predict_proba(X_mm[m_te])[:, 1]))
        return g, clf, auc, int(y_tr.sum()), int(len(y_tr)), int(y_te.sum()), int(len(y_te))

    results = Parallel(n_jobs=6)(delayed(fit_g)(g) for g in ACTIVE_GROUPS)
    models = {}
    metric_rows = []
    beta_rows = {}
    for g, clf, auc, n_tr_p, n_tr, n_te_p, n_te in results:
        models[g] = clf
        beta_rows[f"Group {g}"] = clf.coef_[0]
        metric_rows.append(dict(
            group=g, n_tr_pos=n_tr_p, n_tr_total=n_tr, pct_tr_pos=n_tr_p / n_tr,
            n_te_pos=n_te_p, n_te_total=n_te, pct_te_pos=n_te_p / n_te,
            heldout_auroc=auc, max_abs_beta=float(np.abs(clf.coef_[0]).max()),
        ))
        print(f"  Group {g}: held-out AUROC={auc:.4f} (tr {n_tr_p:,}/{n_tr:,}, te {n_te_p:,}/{n_te:,})", flush=True)

    df_betas = pd.DataFrame(beta_rows, index=feats).T
    df_metrics = pd.DataFrame(metric_rows)
    df_betas.to_csv(os.path.join(OPT_DIR, "within_group_salience_betas.csv"))
    df_metrics.to_csv(os.path.join(OPT_DIR, "within_group_salience_metrics.csv"), index=False)
    with open(os.path.join(OPT_DIR, "within_group_salience_models.pkl"), "wb") as f:
        pickle.dump(models, f)

    # 2. Spatial hexbin coupling of P(score > 0 | group g) across all 254 biopsies
    P_sal = np.column_stack([models[g].predict_proba(X_mm)[:, 1] for g in ACTIVE_GROUPS])
    row_names = [f"Prob_{g}" for g in ACTIVE_GROUPS]
    mats = []
    for sid in sids_all:
        m = sids == sid
        bids = hexbin_ids(XY[m], gridsize=30)
        uniq_b, inv = np.unique(bids, return_inverse=True)
        nb = len(uniq_b)
        if nb < 3:
            continue
        cnt = np.bincount(inv, minlength=nb).astype(np.float64)[:, None]
        Pm = np.zeros((nb, len(ACTIVE_GROUPS)), dtype=np.float64)
        Xm = np.zeros((nb, len(feats)), dtype=np.float64)
        np.add.at(Pm, inv, P_sal[m])
        np.add.at(Xm, inv, X_mm[m])
        Pm /= cnt
        Xm /= cnt
        Pc = Pm - Pm.mean(0, keepdims=True)
        Xc = Xm - Xm.mean(0, keepdims=True)
        P_norm = np.sqrt((Pc ** 2).sum(0, keepdims=True))
        X_norm = np.sqrt((Xc ** 2).sum(0, keepdims=True))
        denom = P_norm.T @ X_norm
        R = np.where(denom > 1e-12, (Pc.T @ Xc) / np.where(denom > 1e-12, denom, 1.0), 0.0)
        mats.append(R)

    stack = np.stack(mats)
    coup_mean = pd.DataFrame(stack.mean(0), index=row_names, columns=feats)
    coup_std = pd.DataFrame(stack.std(0), index=row_names, columns=feats)
    coup_mean.to_csv(os.path.join(OPT_DIR, "within_group_salience_coupling_mean.csv"))
    coup_std.to_csv(os.path.join(OPT_DIR, "within_group_salience_coupling_std.csv"))
    print(f"  Spatial coupling for P(score>0 | group g) computed over {len(mats)} biopsies "
          f"(max |r|={np.abs(coup_mean.to_numpy()).max():.3f})", flush=True)

    # 3. Within-group univariate DE (score > 0 vs score <= 0 inside group g)
    de_rows = []
    for g in ACTIVE_GROUPS:
        m1 = (groups == g) & sal
        m0 = (groups == g) & (~sal)
        n1, n0 = int(m1.sum()), int(m0.sum())
        mean1, std1 = X_raw[m1].mean(0), X_raw[m1].std(0, ddof=1)
        mean0, std0 = X_raw[m0].mean(0), X_raw[m0].std(0, ddof=1)
        l2fc = np.log2((mean1 + 1e-12) / (mean0 + 1e-12))
        _, p = ttest_ind_from_stats(mean1, std1, n1, mean0, std0, n0, equal_var=False)
        _, p_adj, _, _ = multipletests(p, alpha=0.05, method="fdr_bh")
        for j, f in enumerate(feats):
            de_rows.append(dict(
                group=g, feature=f, n_sal=n1, n_nonsal=n0,
                log2fc=float(l2fc[j]), p=float(p[j]), p_adj=float(p_adj[j]),
                beta_sal=float(df_betas.at[f"Group {g}", f]),
                coup_sal=float(coup_mean.at[f"Prob_{g}", f]),
            ))
    df_de = pd.DataFrame(de_rows)
    df_de.to_csv(os.path.join(OPT_DIR, "within_group_salience_de.csv"), index=False)

    # 4. Inspect Table 1 short-list features vs within-group salience metrics
    print("\n=== Table 1 short-list features vs within-group salience (score > 0 vs <= 0) ===")
    for g in ACTIVE_GROUPS:
        row = sl_df[sl_df["group"] == g].iloc[0]
        up_list = [x for x in str(row["up"]).split(";") if x and x != "nan"]
        dn_list = [x for x in str(row["down"]).split(";") if x and x != "nan"]
        b_g = df_betas.loc[f"Group {g}"]
        c_g = coup_mean.loc[f"Prob_{g}"]
        top10_b = set(b_g.abs().nlargest(10).index)
        print(f"\nGroup {g} (held-out within-group AUROC={df_metrics.loc[df_metrics.group==g, 'heldout_auroc'].iloc[0]:.3f}):")
        for direction, flist in ((+1, up_list), (-1, dn_list)):
            for f in flist:
                de_r = df_de[(df_de["group"] == g) & (df_de["feature"] == f)].iloc[0]
                same_b = (np.sign(b_g[f]) == direction) and (abs(b_g[f]) >= 1.0)
                same_c = (np.sign(c_g[f]) == direction) and (abs(c_g[f]) >= 0.25)
                same_de = (np.sign(de_r["log2fc"]) == direction) and (de_r["p_adj"] < 0.05)
                in_top10 = f in top10_b and (np.sign(b_g[f]) == direction)
                print(f"  {'UP' if direction>0 else 'DN'} {f:22s}: beta_sal={b_g[f]:+6.2f} "
                      f"coup_sal={c_g[f]:+5.2f} l2fc={de_r['log2fc']:+5.2f} "
                      f"[top10={in_top10}, |b|>=1={same_b}, |r|>=0.25={same_c}, DE={same_de}]")

    print(f"\nDone in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
