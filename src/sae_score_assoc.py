"""
Prospect-score association of SAE latents (TODO 22, item 5; 2026-12-09).

For one SAE `apply` output (token- or cell-level; same inputs as token_sae_features.py), on the same picked cells
(up to --per-sample per sample, rng 0) and the same fold-0 sample split (StratifiedKFold(5, shuffle, 42) over samples):
  - refit the prospector kernel on fold 0's training samples only (as pythia_features.py / everywhere else),
  - score every picked cell with it; flagged = score > 0,
  - per latent firing in >= --min-frac of picked cells: Spearman rho with the score on training and held-out cells,
    and held-out AUROC for flagged status.
Reference rows: the same statistics for the 34 raw features.
Writes outputs/<token|cell>_sae_<name>_score_assoc.csv and prints a summary (largest held-out |rho| etc.).
"""
import argparse
import json
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
import scipy.sparse as sp

import run_verifier_suite as rvs

OUT = rvs.DEFAULT_OUTPUTS_DIR


def rank_stats(Zd, score, flagged):
    """Spearman rho with score and AUROC for flagged, per column of dense Zd (ties averaged)."""
    from scipy.stats import rankdata

    R = rankdata(Zd, axis=0)
    rs = rankdata(score)
    Rc = R - R.mean(0)
    rsc = rs - rs.mean()
    rho = (Rc * rsc[:, None]).sum(0) / np.sqrt((Rc ** 2).sum(0) * (rsc ** 2).sum() + 1e-300)
    n1, n0 = flagged.sum(), (~flagged).sum()
    auc = (R[flagged].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return rho, auc


def _self_check():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    Z = np.where(rng.random((400, 3)) < 0.6, 0, rng.random((400, 3)))
    s = rng.normal(size=400) + Z[:, 0]
    rho, auc = rank_stats(Z, s, s > 0)
    assert np.allclose(rho, [spearmanr(Z[:, j], s)[0] for j in range(3)])
    assert np.allclose(auc, [roc_auc_score(s > 0, Z[:, j]) for j in range(3)])


def main():
    from sklearn.model_selection import StratifiedKFold

    import fig_common as fc
    import prospect_population as pp
    import run_symmetric_saliency as rss
    from prospector_evidence import RAW_FEATURES
    from utils import deserialize, deserialize_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", type=int, default=8192)
    p.add_argument("--run", default="_panel")
    p.add_argument("--tag", default="nophospho")
    p.add_argument("--prefix", default="pythia_token_sae", help="pythia_token_sae | pythia_cell_sae")
    p.add_argument("--per-sample", type=int, default=400)
    p.add_argument("--min-frac", type=float, default=0.005, help="as token_sae_features --auroc-min-frac")
    p.add_argument("--highlight", default="", help="comma-separated latents to print (e.g. the Fig. 6C picks)")
    args = p.parse_args()
    _self_check()

    # --- same cells as token_sae_features.py ---
    name = f"{args.latents}{args.run}_{args.tag}"
    f = np.load(os.path.join(OUT, f"{args.prefix}_{name}_cells.npz"))
    sid, node, indptr, L = f["sample_id"], f["node"], f["indptr"], int(f["n_latents"])
    rng = np.random.default_rng(0)
    order = pd.Series(np.arange(len(sid))).groupby(sid)
    pick = np.sort(np.concatenate([rng.choice(ix, min(len(ix), args.per_sample), replace=False)
                                   for ix in order.indices.values()]))
    starts, ends = indptr[pick], indptr[pick + 1]
    take = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends)])
    sub_ptr = np.concatenate([[0], np.cumsum(ends - starts)])
    Z = sp.csr_matrix((f["max_act"][take].astype(np.float32), f["col"][take], sub_ptr), shape=(len(pick), L))
    del f, take

    tab = fc.cell_table().set_index(["sample_id", "node"])
    key = pd.MultiIndex.from_arrays([sid[pick], node[pick]], names=["sample_id", "node"])
    obs = tab.reindex(key)
    assert obs["group"].notna().all(), "picked cells missing from the cell table"
    s_lab = obs.reset_index().groupby("sample_id")["label"].first()
    tr_s, te_s = next(StratifiedKFold(5, shuffle=True, random_state=42).split(s_lab.index, s_lab.to_numpy()))
    train_samples = set(s_lab.index[tr_s])
    tr = np.isin(sid[pick], list(train_samples))
    te = ~tr

    # --- fold-0 kernel on training samples only -> prospect score of the picked cells ---
    label_dict = deserialize(rvs.DEFAULT_LABEL_DICT)
    model = deserialize_model(rvs.DEFAULT_K2MODEL_PATH)
    counts = pp.load_counts(rvs.DEFAULT_GRAPHS_DIR, rvs.DEFAULT_K2MODEL_PATH, 1,
                            os.path.join(OUT, "prospect_neighbor_counts.pkl"))
    sprites = pp.sprite_vectors(counts)
    sids = sorted(sprites)
    X = np.stack([sprites[s] for s in sids])
    y = np.array([label_dict[s] for s in sids])
    assert all(int(label_dict[s]) == int(l) for s, l in s_lab.items()), "cell-table labels != label dict"
    B_all = pp.fit_inferential_kernel(X, y, model.hparams["alpha"], model.hparams["tau"])
    assert np.allclose(B_all, model.B), "refit on all samples doesn't reproduce the saved kernel"
    trm = np.array([s in train_samples for s in sids])
    B = pp.fit_inferential_kernel(X[trm], y[trm], model.hparams["alpha"], model.hparams["tau"])
    allscore = pd.Series(np.asarray(pp.cell_scores(counts, B)),
                         index=pd.MultiIndex.from_frame(counts[["sample_id", "node"]]))
    score = allscore.reindex(key).to_numpy()
    assert np.isfinite(score).all(), "picked cells missing from the neighborhood counts"
    flagged = score > 0
    print(f"{name}: {len(pick)} cells ({tr.sum()} train / {te.sum()} held-out); "
          f"flagged {flagged[tr].mean():.3f} / {flagged[te].mean():.3f}", flush=True)

    # --- latents ---
    frac = np.asarray((Z > 0).mean(0)).ravel()
    common = np.flatnonzero(frac >= args.min_frac)
    Zc = Z[:, common].tocsc()
    rho_tr, rho_te, auc_te = (np.zeros(len(common)) for _ in range(3))
    for c0 in range(0, len(common), 1000):
        blk = slice(c0, c0 + 1000)
        rho_tr[blk], _ = rank_stats(Zc[tr][:, blk].toarray(), score[tr], flagged[tr])
        rho_te[blk], auc_te[blk] = rank_stats(Zc[te][:, blk].toarray(), score[te], flagged[te])
    res = pd.DataFrame({"latent": common, "frac_active": frac[common], "rho_train": rho_tr,
                        "rho_heldout": rho_te, "flagged_auroc_heldout": auc_te})
    lat_csv = os.path.join(OUT, f"{'token' if args.prefix == 'pythia_token_sae' else 'cell'}_sae_{name}_latents.csv")
    if os.path.exists(lat_csv):
        lat = pd.read_csv(lat_csv)
        keep = [c for c in ["latent", "origin", "best_marker", "best_marker_r", "best_group", "best_group_auroc",
                            "top_cell_types"] if c in lat]
        res = res.merge(lat[keep], on="latent", how="left")

    # --- raw-feature reference ---
    values, vobs = rss.load_values("raw34d")
    raw = values[pd.MultiIndex.from_frame(vobs[["sample_id", "node"]]).get_indexer(key)].astype(np.float64)
    del values, vobs
    r_tr, _ = rank_stats(raw[tr], score[tr], flagged[tr])
    r_te, a_te = rank_stats(raw[te], score[te], flagged[te])
    ref = pd.DataFrame({"latent": [f"raw:{m}" for m in RAW_FEATURES], "rho_train": r_tr, "rho_heldout": r_te,
                        "flagged_auroc_heldout": a_te})
    out = pd.concat([res, ref], ignore_index=True)
    pre = os.path.join(OUT, f"{'token' if args.prefix == 'pythia_token_sae' else 'cell'}_sae_{name}_score_assoc.csv")
    out.to_csv(pre, index=False)

    top = res.reindex(res.rho_train.abs().sort_values(ascending=False).index).head(10)
    flag_dist = np.maximum(res.flagged_auroc_heldout, 1 - res.flagged_auroc_heldout)
    summary = {"run": name, "latents_tested": int(len(res)),
               "max_abs_rho_heldout": float(res.rho_heldout.abs().max()),
               "latent_max_abs_rho_heldout": int(res.latent[res.rho_heldout.abs().idxmax()]),
               "heldout_rho_of_top_train_latent": float(top.rho_heldout.iloc[0]),
               "n_abs_rho_heldout_ge_0.2": int((res.rho_heldout.abs() >= 0.2).sum()),
               "max_flagged_auroc_dist_heldout": float(flag_dist.max()),
               "raw_max_abs_rho_heldout": float(ref.rho_heldout.abs().max()),
               "raw_best_feature": ref.latent[ref.rho_heldout.abs().idxmax()],
               "flagged_frac_heldout": float(flagged[te].mean())}
    json.dump(summary, open(pre.replace(".csv", "_summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1))
    print("top 10 latents by |training rho|:")
    print(top.round(3).to_string(index=False))
    if args.highlight:
        hl = [int(x) for x in args.highlight.split(",")]
        print("highlighted latents:")
        print(res[res.latent.isin(hl)].round(3).to_string(index=False))
    print("raw features, top 5 by |held-out rho|:")
    print(ref.reindex(ref.rho_heldout.abs().sort_values(ascending=False).index).head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
