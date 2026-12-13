"""
Destructive-side (negative kernel) decomposition and Group-10-border characterization.

1. Decomposes all score < 0 cells (129,873) into Group 8 neighborhoods (74.1%; non-prognostic
   patient-specific state, Cox mv p=0.29) vs Group 10 neighborhoods (Group 10 itself is 100%
   score < 0 and independently predicts higher mortality: Cox mv HR=1.254, p=0.0158).
2. Inside the three groups with negative kernel edges to Group 10 -- Group 11 ((10,11)=-1.76),
   Group 5 ((5,10)=-1.06), and Group 0 ((0,10)=-1.00) -- fits strict fold-0 sample-level
   within-group ElasticNet classifiers distinguishing Group-10-adjacent (n10 > 0, n8 == 0)
   from non-adjacent (n10 == 0, n8 == 0) cells, plus univariate Welch t-test + BH-FDR.

Saves notebooks/spatial-bio/outputs/optionA_sign/group10_border_summary.csv.

Usage:
  python src/destructive_group10_border.py
"""
import glob
import os
import pickle
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

import fig_common as fc

OPT = os.path.join(fc.OUT, "optionA_sign")
OUT_CSV = os.path.join(OPT, "group10_border_summary.csv")


def main():
    meta = pd.read_pickle(os.path.join(OPT, "cell_salience_table.pkl"))
    counts = pd.read_pickle(os.path.join(fc.OUT, "prospect_neighbor_counts.pkl"))
    betas_all = pd.read_csv(os.path.join(OPT, "betas_12groups.csv"), index_col=0)
    feats = list(betas_all.columns)
    with open(os.path.join(OPT, "minmax_scaler_fold0.pkl"), "rb") as f:
        scaler = pickle.load(f)

    m = meta.merge(counts[["sample_id", "node", "n8", "n10"]], on=["sample_id", "node"])
    sids_all = np.array(sorted(m["sample_id"].unique()))
    y_samp = np.array([int(m.loc[m["sample_id"] == s, "label"].iloc[0]) for s in sids_all])
    tr_i, te_i = next(StratifiedKFold(5, shuffle=True, random_state=42).split(sids_all, y_samp))
    tr_sids, te_sids = set(sids_all[tr_i]), set(sids_all[te_i])

    X_list, sid_list, grp_list, n8_list, n10_list = [], [], [], [], []
    m_by_sid = {s: sub for s, sub in m.groupby("sample_id", sort=False)}
    for p in sorted(glob.glob(os.path.join(fc.GRAPHS_DIR, "*.obj"))):
        sid = fc.sample_id(p)
        if sid not in m_by_sid:
            continue
        with open(p, "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        sub = m_by_sid[sid].set_index("node").reindex(nodes)
        X_list.append(np.stack([np.asarray(G.nodes[n]["raw"], dtype=np.float32) for n in nodes]))
        sid_list.append(np.full(len(nodes), sid, dtype=np.int32))
        grp_list.append(sub["group"].to_numpy(dtype=np.int16))
        n8_list.append(sub["n8"].to_numpy(dtype=np.int32))
        n10_list.append(sub["n10"].to_numpy(dtype=np.int32))

    X_raw = np.vstack(X_list)
    X_mm = scaler.transform(X_raw).astype(np.float32)
    sids = np.concatenate(sid_list)
    groups = np.concatenate(grp_list)
    n8 = np.concatenate(n8_list)
    n10 = np.concatenate(n10_list)
    is_tr = np.isin(sids, list(tr_sids))
    is_te = np.isin(sids, list(te_sids))

    rows = []
    for g in [11, 5, 0]:
        mg = (groups == g) & (n8 == 0)
        y_adj = n10 > 0
        tr_m, te_m = mg & is_tr, mg & is_te
        clf = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
            class_weight="balanced", max_iter=300, random_state=42,
        )
        clf.fit(X_mm[tr_m], y_adj[tr_m].astype(int))
        auc = float(roc_auc_score(y_adj[te_m].astype(int), clf.predict_proba(X_mm[te_m])[:, 1]))
        bg = clf.coef_.ravel()
        a, b = X_raw[mg & y_adj], X_raw[mg & ~y_adj]
        l2fc = np.log2((a.mean(0) + 1e-9) / (b.mean(0) + 1e-9))
        padj = multipletests(ttest_ind(a, b, axis=0, equal_var=False)[1], method="fdr_bh")[1]
        for i, feat in enumerate(feats):
            rows.append({
                "group": g, "n_adj": int(y_adj[mg].sum()), "n_total_no_g8": int(mg.sum()),
                "heldout_auroc": auc, "feature": feat, "beta": float(bg[i]),
                "log2fc": float(l2fc[i]), "p_adj": float(padj[i]),
            })
        print(f"Group {g}: n_adj={y_adj[mg].sum():,}/{mg.sum():,}, held-out AUROC={auc:.4f}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
