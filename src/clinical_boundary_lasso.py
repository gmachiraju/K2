"""
Reproducible 5-seed x 5-fold (25-fold) leak-free repeated CV benchmark comparing clinical staging
alone against compact interpretable Prospector spatial features (flagged fraction, 1-hop boundary/
interface area features, fold-kernel scalars/interfaces, 90d sprites, and flagged-cell + fraction
raw features) on the n=253 AJCC-staged NSCLC cohort.

Strictly leak-free within every outer fold:
  - Fold-refit prospector kernel fit ONLY on outer-fold training biopsies
  - StandardScaler & nested inner-5-fold LASSO regularization fit ONLY on outer-fold training biopsies
  - Reports 5-seed mean +/- s.d. of 5-fold CV AUROC (all n=253), censoring-excluded AUROC (n=192),
    and right-censored Harrell's C-index on continuous survival months + event status.

Writes notebooks/spatial-bio/outputs/optionA_sign/clinical_boundary_lasso.csv.

Usage:
  python src/clinical_boundary_lasso.py
"""
import glob
import os
import pickle
import sys
import warnings

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import fig_common as fc
import prospect_population as pp

CLINICAL_CSV = os.path.join(fc.HAZY_DATA, "GE_Lung", "full_clinical.csv")
OPT = os.path.join(fc.OUT, "optionA_sign")
META_PKL = os.path.join(OPT, "cell_salience_table.pkl")
COUNTS_PKL = os.path.join(fc.OUT, "prospect_neighbor_counts.pkl")
BETAS_CSV = os.path.join(OPT, "betas_12groups.csv")
OUT_CSV = os.path.join(OPT, "clinical_boundary_lasso.csv")

SEEDS = [42, 0, 1, 2, 3]
BND_CLEAN = [
    "area_iface_0_5",
    "area_iface_0_nonepi",
    "area_iface_0_6",
    "area_iface_10_border",
    "area_g0",
    "area_g5",
    "area_g10",
    "area_g8",
    "iface_ratio_g0",
    "iface_ratio_g10",
]


def harrell_c_index(times, events, scores):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    s = np.asarray(scores, dtype=float)
    conc, perm = 0.0, 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        m = t > t[i]
        if not np.any(m):
            continue
        perm += m.sum()
        conc += np.sum(s[m] > s[i]) + 0.5 * np.sum(s[m] == s[i])
    return float(conc / perm) if perm > 0 else np.nan


def cc_stats(mask, adj, xy, core_r):
    """Connected-component topology & normalized spatial scattering for a boolean node mask."""
    n = len(mask)
    idx_on = np.flatnonzero(mask)
    if len(idx_on) == 0:
        return dict(n_cc=0.0, lcc_frac=0.0, cc_gt10_frac=0.0, cc_entropy=0.0, scatter=0.0)
    visited = np.zeros(n, dtype=bool)
    sizes = []
    for start in idx_on:
        if visited[start]:
            continue
        stack = [int(start)]
        visited[start] = True
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            for v in adj[u]:
                if mask[v] and not visited[v]:
                    visited[v] = True
                    stack.append(v)
        sizes.append(sz)
    sizes = np.array(sizes, dtype=float)
    p = sizes / sizes.sum()
    ent = float(-np.sum(p * np.log(p + 1e-12)))
    xy_on = xy[idx_on]
    xy_c = xy_on - xy_on.mean(axis=0)
    scat = float(np.sqrt(np.mean(np.sum(xy_c ** 2, axis=1))) / core_r)
    return dict(
        n_cc=float(len(sizes)) / max(n / 1000.0, 1.0),
        lcc_frac=float(sizes.max() / n),
        cc_gt10_frac=float(sizes[sizes > 10].sum() / n),
        cc_entropy=ent,
        scatter=scat,
    )


def moran_i_graph(vals, edges):
    """Exact graph Moran's I for a continuous node vector on an undirected edge list."""
    if len(edges) == 0:
        return 0.0
    z = vals - vals.mean()
    denom = float(np.sum(z ** 2))
    if denom < 1e-12:
        return 0.0
    num = 2.0 * float(np.sum(z[edges[:, 0]] * z[edges[:, 1]]))
    S0 = 2.0 * len(edges)
    return float((len(vals) / S0) * (num / denom))


def extract_graph_features(sids):
    feats = list(pd.read_csv(BETAS_CSV, index_col=0).columns)
    area_idx = feats.index("AREA_CELL")
    path_by_sid = {fc.sample_id(p): p for p in glob.glob(os.path.join(fc.GRAPHS_DIR, "*.obj"))}

    rows, stat_rows = [], []
    raw_by_sid, grp_by_sid, area_by_sid, edges_by_sid = {}, {}, {}, {}
    xy_by_sid, adj_by_sid, core_r_by_sid = {}, {}, {}
    raw_means, raw_grp_means, raw_grp_counts = {}, {}, {}

    for sid in sids:
        with open(path_by_sid[int(sid)], "rb") as f:
            G = pickle.load(f)
        nodes = sorted(G.nodes)
        idx_map = {n: i for i, n in enumerate(nodes)}
        a = G.nodes
        raw = np.stack([np.asarray(a[n]["raw"], dtype=np.float32) for n in nodes])
        xy = np.stack([np.asarray(a[n]["center_coord"], dtype=np.float64) for n in nodes])
        grp = np.array([int(a[n]["concept"]) for n in nodes], dtype=np.int16)
        area = np.maximum(raw[:, area_idx].astype(np.float64), 0.0)
        tot_area = float(area.sum()) + 1e-12
        n_cells = len(nodes)
        xy_c = xy - xy.mean(axis=0)
        core_r = float(np.sqrt(np.mean(np.sum(xy_c ** 2, axis=1)))) + 1e-9

        raw_by_sid[sid] = raw
        grp_by_sid[sid] = grp
        area_by_sid[sid] = area
        xy_by_sid[sid] = xy
        core_r_by_sid[sid] = core_r
        raw_means[sid] = raw.mean(axis=0)

        gm = np.zeros((12, raw.shape[1]), dtype=np.float64)
        gc = np.zeros(12, dtype=np.float64)
        for g in range(12):
            m = grp == g
            gc[g] = m.sum()
            if m.any():
                gm[g] = raw[m].mean(axis=0)
        raw_grp_means[sid] = gm
        raw_grp_counts[sid] = gc / n_cells

        edges = np.array([(idx_map[u], idx_map[v]) for u, v in G.edges if u != v], dtype=np.int32)
        if len(edges) == 0:
            edges = np.zeros((0, 2), dtype=np.int32)
        edges_by_sid[sid] = edges
        adj = [[] for _ in range(n_cells)]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        adj_by_sid[sid] = adj

        n_e = max(len(edges), 1)
        gu = grp[edges[:, 0]] if len(edges) else np.array([], dtype=np.int16)
        gv = grp[edges[:, 1]] if len(edges) else np.array([], dtype=np.int16)

        def bmask(g1, g2):
            bm = np.zeros(n_cells, dtype=bool)
            if len(edges):
                pm = (np.isin(gu, list(g1)) & np.isin(gv, list(g2))) | (np.isin(gv, list(g1)) & np.isin(gu, list(g2)))
                if pm.any():
                    bm[edges[pm, 0]] = True
                    bm[edges[pm, 1]] = True
                return bm, float(pm.sum() / n_e)
            return bm, 0.0

        bm_0_5, ef_0_5 = bmask({0}, {5})
        bm_0_ne, ef_0_ne = bmask({0}, {4, 5, 7})
        bm_0_6, ef_0_6 = bmask({0}, {6})
        bm_10_b, ef_10_b = bmask({10}, {0, 5, 11})
        m_g0, m_g5, m_g10, m_g8 = (grp == 0), (grp == 5), (grp == 10), (grp == 8)

        rows.append(dict(
            sample_id=sid,
            area_iface_0_5=float(area[bm_0_5].sum() / tot_area),
            area_iface_0_nonepi=float(area[bm_0_ne].sum() / tot_area),
            area_iface_0_6=float(area[bm_0_6].sum() / tot_area),
            area_iface_10_border=float(area[bm_10_b].sum() / tot_area),
            area_g0=float(area[m_g0].sum() / tot_area),
            area_g5=float(area[m_g5].sum() / tot_area),
            area_g10=float(area[m_g10].sum() / tot_area),
            area_g8=float(area[m_g8].sum() / tot_area),
            iface_ratio_g0=float((bm_0_ne & m_g0).sum() / max(m_g0.sum(), 1)),
            iface_ratio_g10=float((bm_10_b & m_g10).sum() / max(m_g10.sum(), 1)),
        ))

        g_frac = gc / n_cells
        g_ent = float(-np.sum(g_frac * np.log(g_frac + 1e-12)))
        homophily = float((gu == gv).mean()) if len(edges) else 0.0
        is_epi = np.isin(grp, [0, 2, 3, 6, 9, 10, 11])
        epi_ne_edges = float((is_epi[edges[:, 0]] != is_epi[edges[:, 1]]).mean()) if len(edges) else 0.0
        cc0 = cc_stats(m_g0, adj, xy, core_r)
        cc5 = cc_stats(m_g5, adj, xy, core_r)
        cc10 = cc_stats(m_g10, adj, xy, core_r)

        def perim_ratio(g):
            ng = int((grp == g).sum())
            if ng == 0 or len(edges) == 0:
                return 0.0
            cross = ((gu == g) ^ (gv == g)).sum()
            return float(cross / np.sqrt(ng))

        stat_rows.append({
            "sample_id": sid,
            **{f"gfrac_{g}": float(g_frac[g]) for g in range(12)},
            "group_entropy": g_ent,
            "homophily": homophily,
            "epi_ne_edge_frac": epi_ne_edges,
            "area_iface_0_5": float(area[bm_0_5].sum() / tot_area),
            "area_iface_0_ne": float(area[bm_0_ne].sum() / tot_area),
            "area_iface_0_6": float(area[bm_0_6].sum() / tot_area),
            "area_iface_10_b": float(area[bm_10_b].sum() / tot_area),
            "ef_0_5": ef_0_5, "ef_0_ne": ef_0_ne, "ef_0_6": ef_0_6, "ef_10_b": ef_10_b,
            "area_g0": float(area[m_g0].sum() / tot_area),
            "area_g5": float(area[m_g5].sum() / tot_area),
            "area_g10": float(area[m_g10].sum() / tot_area),
            "area_g8": float(area[m_g8].sum() / tot_area),
            "iface_ratio_g0": float((bm_0_ne & m_g0).sum() / max(m_g0.sum(), 1)),
            "iface_ratio_g10": float((bm_10_b & m_g10).sum() / max(m_g10.sum(), 1)),
            "g0_lcc": cc0["lcc_frac"], "g0_ncc": cc0["n_cc"], "g0_scat": cc0["scatter"], "g0_perim": perim_ratio(0),
            "g5_lcc": cc5["lcc_frac"], "g5_ncc": cc5["n_cc"], "g5_scat": cc5["scatter"],
            "g10_lcc": cc10["lcc_frac"], "g10_ncc": cc10["n_cc"], "g10_scat": cc10["scatter"], "g10_perim": perim_ratio(10),
        })

    bdf = pd.DataFrame(rows).set_index("sample_id")
    sdf = pd.DataFrame(stat_rows).set_index("sample_id")
    gmeta = dict(
        raw=raw_by_sid, grp=grp_by_sid, area=area_by_sid, edges=edges_by_sid,
        xy=xy_by_sid, adj=adj_by_sid, core_r=core_r_by_sid,
        raw_means=raw_means, raw_grp_means=raw_grp_means, raw_grp_counts=raw_grp_counts,
    )
    return bdf, sdf, gmeta


def fold_kernel_features(counts, sids, B_f, gmeta):
    sc_all = pp.cell_scores(counts, B_f)
    df_sc = pd.DataFrame({"sid": counts["sample_id"].to_numpy(), "node": counts["node"].to_numpy(), "sc": sc_all})
    sc_by_sid = {sid: sub.sort_values("node")["sc"].to_numpy() for sid, sub in df_sc.groupby("sid", sort=False)}

    w_node, W_edge = pp.kernel_arrays(B_f)
    pos_pairs = {(i, j) for i in range(12) for j in range(12) if i != j and W_edge[i, j] > 0}
    neg_pairs = {(i, j) for i in range(12) for j in range(12) if i != j and W_edge[i, j] < 0}
    w_signed = w_node + W_edge.sum(axis=1)

    n = len(sids)
    kdf = np.zeros((n, 6), dtype=float)
    krich_rows = []
    kw_all = np.zeros((n, 34), dtype=float)
    kw_flagged = np.zeros((n, 34), dtype=float)

    for idx, sid in enumerate(sids):
        sc = sc_by_sid[int(sid)]
        raw = gmeta["raw"][sid]
        grp = gmeta["grp"][sid]
        area = gmeta["area"][sid]
        edges = gmeta["edges"][sid]
        xy = gmeta["xy"][sid]
        adj = gmeta["adj"][sid]
        core_r = gmeta["core_r"][sid]
        tot_a = float(area.sum()) + 1e-12
        n_e = max(len(edges), 1)

        m_pos = sc > 0
        m_neg = sc < 0
        kdf[idx, 0] = float(m_pos.mean())
        kdf[idx, 1] = float(area[m_pos].sum() / tot_a)
        kdf[idx, 2] = float(area[m_neg].sum() / tot_a)
        kdf[idx, 3] = float(sc.mean())

        if len(edges):
            u, v = edges[:, 0], edges[:, 1]
            gu, gv = grp[u], grp[v]
            ew = W_edge[gu, gv]
            mp = (gu != gv) & (ew > 0)
            mn = (gu != gv) & (ew < 0)
            bp = np.zeros(len(grp), dtype=bool)
            bn = np.zeros(len(grp), dtype=bool)
            if mp.any():
                bp[u[mp]] = True
                bp[v[mp]] = True
            if mn.any():
                bn[u[mn]] = True
                bn[v[mn]] = True
            kdf[idx, 4] = float(area[bp].sum() / tot_a)
            kdf[idx, 5] = float(area[bn].sum() / tot_a)

            perim_pos_e = float((m_pos[u] ^ m_pos[v]).sum())
            perim_neg_e = float((m_neg[u] ^ m_neg[v]).sum())
            energy_1hop_pos = float(ew[ew > 0].sum() / n_e)
            energy_1hop_neg = float(ew[ew < 0].sum() / n_e)
            energy_1hop_net = float(ew.mean())
            bp_e = np.zeros(len(grp), dtype=bool)
            bn_e = np.zeros(len(grp), dtype=bool)
            mpe, mne = ew > 0, ew < 0
            if mpe.any():
                bp_e[u[mpe]] = True
                bp_e[v[mpe]] = True
            if mne.any():
                bn_e[u[mne]] = True
                bn_e[v[mne]] = True
            area_kpos_if = float(area[bp_e].sum() / tot_a)
            area_kneg_if = float(area[bn_e].sum() / tot_a)
            mi_sc = moran_i_graph(sc, edges)
        else:
            perim_pos_e = perim_neg_e = 0.0
            energy_1hop_pos = energy_1hop_neg = energy_1hop_net = 0.0
            area_kpos_if = area_kneg_if = mi_sc = 0.0

        qs = np.quantile(sc, [0.10, 0.25, 0.50, 0.75, 0.90])
        pos_sum = float(sc[m_pos].sum())
        neg_sum = float((-sc[m_neg]).sum())
        asym = (pos_sum - neg_sum) / (pos_sum + neg_sum + 1e-9)
        ccp = cc_stats(m_pos, adj, xy, core_r)
        ccn = cc_stats(m_neg, adj, xy, core_r)

        krich_rows.append([
            float(m_pos.mean()), float(m_neg.mean()),
            float(area[m_pos].sum() / tot_a), float(area[m_neg].sum() / tot_a),
            float(sc.mean()), float(sc.std()),
            float(skew(sc)) if sc.std() > 1e-9 else 0.0, float(asym),
            float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]), float(qs[3] - qs[1]),
            float((sc > 20).mean()), float((sc > 40).mean()), float((sc > 60).mean()),
            float((sc < -20).mean()), float((sc < -50).mean()),
            ccp["n_cc"], ccp["lcc_frac"], ccp["cc_gt10_frac"], ccp["cc_entropy"], ccp["scatter"],
            ccn["n_cc"], ccn["lcc_frac"], ccn["cc_gt10_frac"], ccn["scatter"],
            perim_pos_e / n_e, perim_pos_e / np.sqrt(max(int(m_pos.sum()), 1)),
            perim_neg_e / n_e, perim_neg_e / np.sqrt(max(int(m_neg.sum()), 1)),
            energy_1hop_pos, energy_1hop_neg, energy_1hop_net,
            area_kpos_if, area_kneg_if, mi_sc,
        ])

        wk = gmeta["raw_grp_counts"][sid] * w_signed
        denom = np.abs(wk).sum()
        if denom > 0:
            kw_all[idx] = (wk[:, None] * gmeta["raw_grp_means"][sid]).sum(axis=0) / denom

        if m_pos.any():
            r_f = raw[m_pos]
            g_f = grp[m_pos]
            n_f = len(g_f)
            gm_f = np.zeros((12, 34), dtype=float)
            gc_f = np.zeros(12, dtype=float)
            for g in range(12):
                mg = g_f == g
                if mg.any():
                    gc_f[g] = mg.sum() / n_f
                    gm_f[g] = r_f[mg].mean(axis=0)
            wk_f = gc_f * w_signed
            df_d = np.abs(wk_f).sum()
            if df_d > 0:
                kw_flagged[idx] = (wk_f[:, None] * gm_f).sum(axis=0) / df_d

    return kdf, np.asarray(krich_rows, dtype=float), kw_all, kw_flagged


def eval_one_seed(get_X_fold, y, surv, event, nc, skf, penalty="l1", C_fixed=None):
    oof = np.zeros(len(y))
    aucs = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        X_tr, X_te = get_X_fold(tr, te)
        sc = StandardScaler().fit(X_tr)
        Xtr_s, Xte_s = sc.transform(X_tr), sc.transform(X_te)
        if C_fixed is not None:
            clf = LogisticRegression(penalty="l2", C=C_fixed, max_iter=2000, random_state=42)
        elif penalty == "l2":
            clf = LogisticRegressionCV(
                Cs=np.logspace(-3.0, 1.5, 18), cv=5, penalty="l2", solver="lbfgs",
                scoring="roc_auc", max_iter=2000, random_state=42,
            )
        else:
            clf = LogisticRegressionCV(
                Cs=np.logspace(-2.5, 1.0, 15), cv=5, penalty=penalty, solver="liblinear",
                scoring="roc_auc", max_iter=3000, random_state=42,
            )
        clf.fit(Xtr_s, y[tr])
        p = clf.predict_proba(Xte_s)[:, 1]
        oof[te] = p
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), float(roc_auc_score(y[nc], oof[nc])), harrell_c_index(surv, event, oof)


def main():
    lbl = pd.read_csv(CLINICAL_CSV)
    meta = pd.read_pickle(META_PKL)
    counts = pd.read_pickle(COUNTS_PKL)
    sprites = pp.sprite_vectors(counts)

    samp = meta.groupby("sample_id").agg(label=("label", "first")).reset_index().merge(
        lbl, left_on="sample_id", right_on="Unique.ID.", how="left"
    )
    samp["stage_ord"] = samp["AJCC.2007.Stage"].map(
        {"IA": 1, "IB": 1, "IIA": 2, "IIB": 2, "IIIA": 3, "IIIB": 3, "IV": 4}
    )
    dfm = samp.dropna(subset=["stage_ord", "Age", "sex", "pathology"]).sort_values("sample_id").reset_index(drop=True)
    dfm["is_A"] = (dfm["pathology"] == "A").astype(float)
    dfm["is_S"] = (dfm["pathology"] == "S").astype(float)
    dfm["T_ord"] = dfm["T"].map({"1a": 1, "1b": 2, "2a": 3, "2b": 4, "3": 5, "4": 6}).astype(float)
    dfm["N_ord"] = dfm["N"].astype(float)
    dfm["grade_clean"] = dfm["grade"].replace(99, np.nan).astype(float)
    dfm["grade_clean"] = dfm["grade_clean"].fillna(dfm["grade_clean"].median())
    dfm["smoker_bin"] = (dfm["smoker"] == 1).astype(float)
    dfm["chemo_yes"] = (dfm["Chemotherapy"] == 2).astype(float)
    dfm["radio_yes"] = (dfm["Radiotherapy"] != 1).astype(float)

    sids = dfm["sample_id"].to_numpy()
    y = dfm["label"].to_numpy(dtype=int)
    surv = dfm["survival"].to_numpy(dtype=float)
    event = dfm["event"].to_numpy(dtype=int)
    nc = (surv >= 60.0) | (event == 1)

    X_clin = dfm[["stage_ord", "is_A", "is_S", "Age", "sex"]].to_numpy(dtype=float)
    X_clin_ext = dfm[["stage_ord", "T_ord", "N_ord", "grade_clean", "smoker_bin",
                      "is_A", "is_S", "Age", "sex"]].to_numpy(dtype=float)
    X_clin_full = dfm[["stage_ord", "T_ord", "N_ord", "grade_clean", "smoker_bin",
                       "chemo_yes", "radio_yes", "is_A", "is_S", "Age", "sex"]].to_numpy(dtype=float)
    X_spr_raw = np.stack([sprites[int(s)] for s in sids]).astype(float)
    X_spr = X_spr_raw / np.maximum(X_spr_raw.sum(axis=1, keepdims=True), 1e-12)

    bdf, sdf, gmeta = extract_graph_features(sids)
    X_bc = bdf.loc[sids, BND_CLEAN].to_numpy(dtype=float)
    X_stat = sdf.loc[sids].to_numpy(dtype=float)
    X_rm = np.stack([gmeta["raw_means"][int(s)] for s in sids]).astype(float)

    acc = {}
    for sd in SEEDS:
        print(f"Running seed {sd}...", flush=True)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
        fcache = {}
        for tr, te in skf.split(X_clin, y):
            Bf = pp.fit_inferential_kernel(X_spr_raw[tr], y[tr], 1e10, 1.0)
            fcache[tuple(te)] = fold_kernel_features(counts, sids, Bf, gmeta)
        specs = [
            ("clinical_only", "Clinical only (5d)", 5,
             lambda tr, te: (X_clin[tr], X_clin[te]), "l2", 1.0),
            ("clinical_ext_only", "Extended clinical: +T/N/grade/smoker (9d, LASSO)", 9,
             lambda tr, te: (X_clin_ext[tr], X_clin_ext[te]), "l1", None),
            ("clinical_full_only", "Full clinical: +T/N/grade/smoker/tx (11d, LASSO)", 11,
             lambda tr, te: (X_clin_full[tr], X_clin_full[te]), "l1", None),
            ("clinical_plus_frac", "Clinical + score > 0 frac (6d)", 6,
             lambda tr, te: (np.c_[X_clin[tr], fcache[tuple(te)][0][tr, 0]],
                             np.c_[X_clin[te], fcache[tuple(te)][0][te, 0]]), "l2", 1.0),
            ("clinical_plus_flagged_kw_frac", "Clinical + flagged kw + frac (40d, LASSO)", 40,
             lambda tr, te: (np.c_[X_clin[tr], fcache[tuple(te)][3][tr], fcache[tuple(te)][0][tr, 0]],
                             np.c_[X_clin[te], fcache[tuple(te)][3][te], fcache[tuple(te)][0][te, 0]]), "l1", None),
            ("clinical_plus_boundaries", "Clinical + 1-hop boundaries (15d, LASSO)", 15,
             lambda tr, te: (np.c_[X_clin[tr], X_bc[tr]], np.c_[X_clin[te], X_bc[te]]), "l1", None),
            ("clinical_plus_boundaries_kernel", "Clinical + boundaries & kernel (21d, LASSO)", 21,
             lambda tr, te: (np.c_[X_clin[tr], fcache[tuple(te)][0][tr], X_bc[tr]],
                             np.c_[X_clin[te], fcache[tuple(te)][0][te], X_bc[te]]), "l1", None),
            ("clinical_plus_static_topo", f"Clinical + static topology/scatter/perim ({5+X_stat.shape[1]}d, LASSO)", 5 + X_stat.shape[1],
             lambda tr, te: (np.c_[X_clin[tr], X_stat[tr]], np.c_[X_clin[te], X_stat[te]]), "l1", None),
            ("clinical_plus_topo_kernel_ridge", f"Clinical + static topo & rich kernel ({5+X_stat.shape[1]+38}d, Ridge)", 5 + X_stat.shape[1] + 38,
             lambda tr, te: (np.c_[X_clin[tr], X_stat[tr], fcache[tuple(te)][1][tr]],
                             np.c_[X_clin[te], X_stat[te], fcache[tuple(te)][1][te]]), "l2", None),
            ("clinical_plus_full_topo_ridge", f"Clinical + full spatial topology & sprites ({5+90+X_stat.shape[1]+38}d, Ridge)", 5 + 90 + X_stat.shape[1] + 38,
             lambda tr, te: (np.c_[X_clin[tr], X_spr[tr], X_stat[tr], fcache[tuple(te)][1][tr]],
                             np.c_[X_clin[te], X_spr[te], X_stat[te], fcache[tuple(te)][1][te]]), "l2", None),
            ("clinical_ext_plus_boundaries_kernel", "Extended clin + boundaries & kernel (25d, LASSO)", 25,
             lambda tr, te: (np.c_[X_clin_ext[tr], fcache[tuple(te)][0][tr], X_bc[tr]],
                             np.c_[X_clin_ext[te], fcache[tuple(te)][0][te], X_bc[te]]), "l1", None),
            ("clinical_full_plus_boundaries_kernel", "Full clin + boundaries & kernel (27d, LASSO)", 27,
             lambda tr, te: (np.c_[X_clin_full[tr], fcache[tuple(te)][0][tr], X_bc[tr]],
                             np.c_[X_clin_full[te], fcache[tuple(te)][0][te], X_bc[te]]), "l1", None),
            ("clinical_plus_sprites", "Clinical + 90d sprites (95d, LASSO)", 95,
             lambda tr, te: (np.c_[X_clin[tr], X_spr[tr]], np.c_[X_clin[te], X_spr[te]]), "l1", None),
            ("all_combined", "All combined + flagged/all raw (213d, LASSO)", 213,
             lambda tr, te: (np.c_[X_clin[tr], fcache[tuple(te)][0][tr], X_bc[tr], X_spr[tr],
                                   fcache[tuple(te)][2][tr], fcache[tuple(te)][3][tr], X_rm[tr]],
                             np.c_[X_clin[te], fcache[tuple(te)][0][te], X_bc[te], X_spr[te],
                                   fcache[tuple(te)][2][te], fcache[tuple(te)][3][te], X_rm[te]]), "l1", None),
        ]
        for key, label, dim, fn, pen, cfix in specs:
            auc5, auc_nc, cidx = eval_one_seed(fn, y, surv, event, nc, skf, penalty=pen, C_fixed=cfix)
            acc.setdefault((key, label, dim), []).append((auc5, auc_nc, cidx))

    rows = []
    for (key, label, dim), vals in acc.items():
        arr = np.array(vals)
        rows.append(dict(
            model=key,
            label=label,
            dim=dim,
            n_seeds=len(SEEDS),
            auroc_mean=float(arr[:, 0].mean()),
            auroc_sd=float(arr[:, 0].std(ddof=1)),
            nocens_mean=float(arr[:, 1].mean()),
            nocens_sd=float(arr[:, 1].std(ddof=1)),
            cox_c_mean=float(arr[:, 2].mean()),
            cox_c_sd=float(arr[:, 2].std(ddof=1)),
        ))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print("\n=== Reproducible 5-Seed x 5-Fold Leak-Free CV (n=253 staged) ===")
    print(out[["label", "dim", "auroc_mean", "auroc_sd", "nocens_mean", "cox_c_mean"]].to_string(index=False))
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
