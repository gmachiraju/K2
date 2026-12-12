"""
Read the LuCA-trained token-level SAEs (pythia_token_sae.py) through the prospector's cell groups, on our cells.
Input: outputs/pythia_token_sae_<latents><run>_<tag>_cells.npz from `apply` (sparse: per cell, each latent's max
activation over the cell's gene words and the marker word it fired on). Per run:
  cells     up to --per-sample cells per sample (seed 0); fold 0 of a 5-fold sample-level split (stratified by class,
            seed 42) gives training samples (selection) and held-out samples (every reported number)
  latents   live = fires in >= --min-frac of the picked cells. Per live latent: firing rate; token share = fraction of
            its firings on its most common marker word (>= 0.9: "token-identity", i.e. mostly marks that the marker is
            in the sentence); held-out AUROC for each group; held-out Pearson r with the 34 raw features; atlas
            annotation (top atlas cell types / genes) and a spelling flag (top-3 atlas genes share a 3-letter prefix
            or a trailing number); r_<feature> = held-out r with each raw feature; auroc_tr_g<g> = training AUROC;
            origin = shared (also fires in >= --min-frac of the annotated atlas cells) or ours-only; the summary also
            counts LuCA-only latents (atlas >= --min-frac, not live on ours)
  named     per group, the best context latent (token share < 0.9, not spelling-flagged) by training AUROC
  probe     12-group logistic probe on live latents (train -> held-out balanced accuracy), vs the dense
            pythia_interpretability probe on the same fold
Writes outputs/token_sae_<latents><run>_<tag>_{latents,named}.csv and _summary.json.

Usage: python src/token_sae_features.py --latents 32768 --run "" --tag nophospho-zpos
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
N_GROUPS = 12


def spelling_flag(top_genes):
    """Top-3 atlas genes share a 3-letter prefix or the same trailing number (e.g. FBXL5/FBXW5/FBXW11)."""
    if not isinstance(top_genes, str):
        return False
    g = [re.sub(r"\(\d+\)$", "", x) for x in top_genes.split(";")][:3]
    if len(g) < 2:
        return False
    suf = [re.search(r"\d+$", x) for x in g]
    return len({x[:3] for x in g}) == 1 or (all(suf) and len({m.group() for m in suf}) == 1)


def auroc_cols(Z, y, R=None):
    """AUROC of each column of dense Z (cells x latents) for binary y, via average ranks (ties handled).
    Pass R = rankdata(Z, axis=0) to reuse ranks across several y."""
    from scipy.stats import rankdata

    R = rankdata(Z, axis=0) if R is None else R
    n1 = y.sum()
    n0 = len(y) - n1
    return (R[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _self_check():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    Z = np.where(rng.random((300, 3)) < 0.6, 0, rng.random((300, 3)))  # sparse-like, many ties at 0
    y = rng.random(300) < 0.3
    assert np.allclose(auroc_cols(Z, y), [roc_auc_score(y, Z[:, j]) for j in range(3)])
    assert spelling_flag("FBXL5(81);FBXW5(74);FBXW11(41)") and spelling_flag("C1orf21(85);C11orf21(11);SNHG21(3)")
    assert not spelling_flag("ECAD(5);KRT8(3);EPCAM(2)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", type=int, default=32768)
    p.add_argument("--run", default="")
    p.add_argument("--tag", default="nophospho-zpos")
    p.add_argument("--prefix", default="pythia_token_sae",
                   help="input files; pythia_cell_sae for pythia_cell_sae.py runs (outputs then cell_sae_*)")
    p.add_argument("--per-sample", type=int, default=400)
    p.add_argument("--min-frac", type=float, default=0.001)
    p.add_argument("--auroc-min-frac", type=float, default=0.005, help="group AUROCs only for latents this common")
    args = p.parse_args()
    _self_check()

    import scipy.sparse as sp
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold

    import fig_common as fc
    import run_symmetric_saliency as rss
    from prospector_evidence import RAW_FEATURES

    name = f"{args.latents}{args.run}_{args.tag}"
    f = np.load(os.path.join(OUT, f"{args.prefix}_{name}_cells.npz"))
    sid, node, indptr = f["sample_id"], f["node"], f["indptr"]
    markers, L = list(f["markers"]), int(f["n_latents"])

    rng = np.random.default_rng(0)
    order = pd.Series(np.arange(len(sid))).groupby(sid)
    pick = np.sort(np.concatenate([rng.choice(ix, min(len(ix), args.per_sample), replace=False)
                                   for ix in order.indices.values()]))
    starts, ends = indptr[pick], indptr[pick + 1]
    take = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends)])
    sub_ptr = np.concatenate([[0], np.cumsum(ends - starts)])
    Z = sp.csr_matrix((f["max_act"][take].astype(np.float32), f["col"][take], sub_ptr), shape=(len(pick), L))
    A = sp.csr_matrix((f["argmax_marker"][take].astype(np.int16) + 1, f["col"][take], sub_ptr), shape=Z.shape) \
        if "argmax_marker" in f else None  # +1: 0 = no fire; cell-level SAEs have no gene words
    del f, take
    print(f"{name}: {len(pick)} cells from {len(np.unique(sid[pick]))} samples; nnz/cell {Z.nnz / len(pick):.0f}", flush=True)

    tab = fc.cell_table().set_index(["sample_id", "node"])
    key = pd.MultiIndex.from_arrays([sid[pick], node[pick]], names=["sample_id", "node"])
    obs = tab.reindex(key)
    assert obs["group"].notna().all(), "picked cells missing from the cell table"
    group = obs["group"].to_numpy().astype(int)
    values, vobs = rss.load_values("raw34d")
    raw = values[pd.MultiIndex.from_frame(vobs[["sample_id", "node"]]).get_indexer(key)].astype(np.float32)
    del values, vobs

    s_lab = obs.reset_index().groupby("sample_id")["label"].first()
    tr_s, te_s = next(StratifiedKFold(5, shuffle=True, random_state=42).split(s_lab.index, s_lab.to_numpy()))
    tr = np.isin(sid[pick], s_lab.index[tr_s])
    te = ~tr

    frac = np.asarray((Z > 0).mean(0)).ravel()
    live = np.flatnonzero(frac >= args.min_frac)
    Zc = Z[:, live].tocsc()
    Ac = A[:, live].tocsc() if A is not None else None
    rows = []
    for k, j in enumerate(live):
        if Ac is None:
            rows.append({"latent": j, "frac_active": frac[j], "token_marker": "", "token_share": np.nan})
            continue
        a = Ac.data[Ac.indptr[k]:Ac.indptr[k + 1]] - 1
        cnt = np.bincount(a, minlength=len(markers))
        rows.append({"latent": j, "frac_active": frac[j], "token_marker": markers[cnt.argmax()],
                     "token_share": cnt.max() / cnt.sum()})
    lat = pd.DataFrame(rows)

    # held-out Pearson r with raw features (sparse-dense products)
    Zt, Xt = Zc[te], raw[te]
    n = Zt.shape[0]
    mz = np.asarray(Zt.mean(0)).ravel()
    sz = np.sqrt(np.maximum(np.asarray(Zt.multiply(Zt).mean(0)).ravel() - mz ** 2, 1e-12))
    Xc = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-12)
    r = np.asarray(Zt.T @ Xc).T / n / sz  # (34, live); centering Z is unnecessary because Xc has mean 0
    R = pd.DataFrame(r.T, columns=RAW_FEATURES)
    lat["best_marker"] = R.abs().idxmax(1)
    lat["best_marker_r"] = [R.loc[i, m] for i, m in enumerate(lat.best_marker)]
    lat = lat.join(R.add_prefix("r_"))

    # group AUROCs (train and held-out) for common latents
    common = np.flatnonzero(lat.frac_active.to_numpy() >= args.auroc_min_frac)
    auc_tr, auc_te = np.zeros((len(common), N_GROUPS)), np.zeros((len(common), N_GROUPS))
    Ztr_all, Zte_all = Zc[tr][:, common], Zc[te][:, common]
    for c0 in range(0, len(common), 1000):  # dense ranks in column chunks to bound memory
        from scipy.stats import rankdata

        Rtr = rankdata(Ztr_all[:, c0:c0 + 1000].toarray(), axis=0)
        Rte = rankdata(Zte_all[:, c0:c0 + 1000].toarray(), axis=0)
        for g in range(N_GROUPS):
            auc_tr[c0:c0 + 1000, g] = auroc_cols(None, group[tr] == g, Rtr)
            auc_te[c0:c0 + 1000, g] = auroc_cols(None, group[te] == g, Rte)
    del Ztr_all, Zte_all
    for g in range(N_GROUPS):
        lat[f"auroc_g{g}"] = np.nan
        lat.loc[common, f"auroc_g{g}"] = auc_te[:, g]
        lat.loc[common, f"auroc_tr_g{g}"] = auc_tr[:, g]
    lat["best_group"] = np.nan
    lat.loc[common, "best_group"] = auc_te.argmax(1)
    lat.loc[common, "best_group_auroc"] = auc_te.max(1)

    ann = pd.read_csv(os.path.join(OUT, f"{args.prefix}_{args.latents}{args.run}_atlas_annot.csv")).set_index("latent")
    lat = lat.join(ann[["frac_cells_firing", "top_cell_types", "top_genes"]].rename(
        columns={"frac_cells_firing": "atlas_frac"}), on="latent")
    # origin: shared = also fires in >= min_frac of the annotated atlas cells (>= 50 of 50k), so its atlas annotation
    # rests on enough cells; ours-only otherwise. Per-cell rates on both sides, and sentence lengths differ (atlas panel
    # ~4-5 words, ours 15-23, full atlas 200), so rates are not comparable across sides; the threshold only asks that
    # the atlas side is not negligible.
    lat["origin"] = np.where(lat.atlas_frac >= args.min_frac, "shared", "ours-only")
    luca_only = int(((ann.frac_cells_firing >= args.min_frac) & ~ann.index.isin(lat.latent)).sum())
    lat["spelling"] = lat.top_genes.apply(spelling_flag)
    lat["context"] = ~(lat.token_share >= 0.9) & ~lat.spelling  # NaN share (cell-level) counts as context

    named = []
    ctx = np.flatnonzero(lat.loc[common, "context"].to_numpy())
    for g in range(N_GROUPS):
        if len(ctx) == 0:
            break
        i = ctx[np.argmax(auc_tr[ctx, g])]
        rowi = lat.loc[common[i]]
        named.append({"group": g, "latent": int(rowi.latent), "auroc_train": auc_tr[i, g], "auroc_heldout": auc_te[i, g],
                      "frac_active": rowi.frac_active, "token_marker": rowi.token_marker, "token_share": rowi.token_share,
                      "best_marker": rowi.best_marker, "best_marker_r": rowi.best_marker_r,
                      "atlas_cell_types": rowi.top_cell_types, "atlas_genes": rowi.top_genes})
    named = pd.DataFrame(named)

    feats = Zc[:, common]
    clf = LogisticRegression(max_iter=300).fit(feats[tr], group[tr])
    bal = balanced_accuracy_score(group[te], clf.predict(feats[te]))
    dense = pd.read_csv(os.path.join(OUT, "pythia_interp_nophospho-zpos" if args.tag == "nophospho-zpos" else
                                     "pythia_interp_nophospho", "pythia_interp_probes.csv"))
    dense0 = dense[(dense.fold == 0) & (dense.source.isin(["pythia", "raw34d"]))].set_index("source").concept_bal_acc

    summary = {"run": name, "cells": int(len(pick)), "live": int(len(live)), "with_group_auroc": int(len(common)),
               "token_identity_frac": float((lat.token_share >= 0.9).mean()), "spelling_frac": float(lat.spelling.mean()),
               "context_frac": float(lat.context.mean()),
               "shared": int((lat.origin == "shared").sum()), "ours_only": int((lat.origin == "ours-only").sum()),
               "luca_only": luca_only,
               "groups_with_context_latent_auroc_ge_0.8": int((named.auroc_heldout >= 0.8).sum()) if len(named) else 0,
               "probe_bal_acc_sae": float(bal), "probe_bal_acc_dense_pythia_fold0": float(dense0.get("pythia", np.nan)),
               "probe_bal_acc_raw_fold0": float(dense0.get("raw34d", np.nan)),
               "note": "fold 0 of this script's sample split; dense numbers are pythia_interpretability fold 0 (its own split)"}
    pre = os.path.join(OUT, f"{'token' if args.prefix == 'pythia_token_sae' else 'cell'}_sae_{name}")
    lat.to_csv(pre + "_latents.csv", index=False)
    named.to_csv(pre + "_named.csv", index=False)
    json.dump(summary, open(pre + "_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(named.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
