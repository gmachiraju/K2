"""
Name Pythia-160m features with the prospector (follow-up to pythia_interpretability.py, which must
have written outputs/pythia_interp_{sae.pt,corr_concepts.csv}).

  dims     every Pythia dim's Pearson r with each concept indicator -> per concept, the top dims;
           dims grouped into "blocks" by their best concept (|r| >= 0.2)
  latents  every live SAE latent's AUROC for each concept, Pearson r with each raw marker, and
           association with the prospect score (Spearman) and flagged status (AUROC)
  named    per concept, the best latents; each named by its top +/- markers and checked against
           the concept's marker signature (outputs/prospector_evidence_concept_markers.csv)
  saliency latents that track the fold-0 prospect score
  check    concept probe on the 12 named latents vs random sets of 12 live latents

Selection uses cells from fold 0's training samples; every reported number is on fold 0's held-out
samples (kernel refit on training samples, as everywhere else). Writes outputs/pythia_features_*.
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import prospect_population as pp
import run_symmetric_saliency as rss
import run_verifier_suite as rvs
from prospector_evidence import RAW_FEATURES
from pythia_interpretability import N_CONCEPTS, TopKSAE, _corr

OUT = rvs.DEFAULT_OUTPUTS_DIR


def auroc_cols(Z, pos):
    """Rank-based AUROC of every column of Z for a boolean label (ties averaged)."""
    from scipy.stats import rankdata

    R = rankdata(Z, axis=0)
    n1, n0 = pos.sum(), (~pos).sum()
    return (R[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _self_check():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    Z = np.where(rng.random((300, 4)) < 0.5, 0, rng.random((300, 4)))  # sparse, tied zeros like SAE codes
    y = rng.random(300) < 0.3
    assert np.allclose(auroc_cols(Z, y), [roc_auc_score(y, Z[:, j]) for j in range(4)]), "rank AUROC != sklearn"


def main():
    import torch
    from scipy.stats import rankdata
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from utils import deserialize, deserialize_model

    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pythia", default="c2s:pythia-160m", help="source the SAE was trained on")
    p.add_argument("--dir", default=OUT, help="pythia_interpretability.py --output-dir; pythia_features_* go here too")
    args = p.parse_args()
    _self_check()
    ck = torch.load(os.path.join(args.dir, "pythia_interp_sae.pt"), weights_only=False)
    d, m = ck["params"][0].shape
    sae = TopKSAE(d, m, ck["k"])
    for p_, v in zip(sae.params, ck["params"]):
        p_.data = v

    label_dict = deserialize(rvs.DEFAULT_LABEL_DICT)
    model = deserialize_model(rvs.DEFAULT_K2MODEL_PATH)
    counts = pp.load_counts(rvs.DEFAULT_GRAPHS_DIR, rvs.DEFAULT_K2MODEL_PATH, 1,
                            os.path.join(OUT, "prospect_neighbor_counts.pkl"))
    sids, X_sprite, y = pp.check_against_saved_model(counts, model, label_dict,
                                                     deserialize(os.path.join(OUT, "labelfree_salient_masks.obj")))
    pick = ck["pick"]
    cells = counts.iloc[pick].reset_index(drop=True)
    concept = cells["concept"].to_numpy()
    key = pd.MultiIndex.from_frame(cells[["sample_id", "node"]])
    feats = {}
    for name, src in (("pythia", args.pythia), ("raw", "raw34d")):
        values, obs = rss.load_values(src)
        feats[name] = values[pd.MultiIndex.from_frame(obs[["sample_id", "node"]]).get_indexer(key)].astype(np.float32)
        del values, obs
    with torch.no_grad():
        Z = sae.encode(torch.tensor((feats["pythia"] - ck["mu"]) / ck["sd"], dtype=torch.float32)).numpy()

    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=42).split(X_sprite, y))
    B = pp.fit_inferential_kernel(X_sprite[tr], y[tr], model.hparams["alpha"], model.hparams["tau"])
    score = np.asarray(pp.cell_scores(counts, B))[pick]
    cell_sample = pd.Index(sids).get_indexer(cells["sample_id"])
    a, b = np.isin(cell_sample, tr), np.isin(cell_sample, te)
    live = np.flatnonzero((Z[a] != 0).any(0) & (Z[b] != 0).any(0))
    Z = Z[:, live]
    print(f"{len(cells)} cells ({a.sum()} train / {b.sum()} held-out); {len(live)} live latents of {m}")

    def stats(mask):
        Zs, Xr = Z[mask], feats["raw"][mask]
        auc = np.stack([auroc_cols(Zs, concept[mask] == c) for c in range(N_CONCEPTS)], 1)
        r_mark = _corr(Zs, Xr)
        rho = _corr(rankdata(Zs, axis=0), rankdata(score[mask])[:, None])[:, 0]
        flag_auc = auroc_cols(Zs, score[mask] > 0)
        return auc, r_mark, rho, flag_auc

    auc_a, rm_a, rho_a, fa_a = stats(a)
    auc_b, rm_b, rho_b, fa_b = stats(b)
    cols_c = [f"concept_{c}" for c in range(N_CONCEPTS)]
    pd.DataFrame(auc_b, index=live, columns=cols_c).rename_axis("latent").to_csv(os.path.join(args.dir, "pythia_features_latent_concept_auroc.csv"))
    pd.DataFrame(rm_b, index=live, columns=RAW_FEATURES).rename_axis("latent").to_csv(os.path.join(args.dir, "pythia_features_latent_marker_r.csv"))

    # named concept latents: top --per-concept by training AUROC; reported on held-out cells
    sig = pd.read_csv(os.path.join(OUT, "prospector_evidence_concept_markers.csv"), index_col=0)[RAW_FEATURES]
    named = []
    for c in range(N_CONCEPTS):
        for rank, j in enumerate(np.argsort(-auc_a[:, c])[:2]):
            order = np.argsort(-rm_b[j])  # "top_pos" = largest r, which can be ~0 or negative; check the matrix
            named.append({"concept": c, "rank": rank, "latent": live[j], "auroc_train": auc_a[j, c],
                          "auroc_heldout": auc_b[j, c], "frac_active": (Z[b, j] > 0).mean(),
                          "top_pos_markers": ";".join(RAW_FEATURES[i] for i in order[:3]),
                          "top_neg_markers": ";".join(RAW_FEATURES[i] for i in order[::-1][:2]),
                          "signature_r": np.corrcoef(rm_b[j], sig.loc[c].to_numpy())[0, 1],
                          "score_spearman_heldout": rho_b[j], "flagged_auroc_heldout": fa_b[j]})
    named = pd.DataFrame(named)
    named.to_csv(os.path.join(args.dir, "pythia_features_named_concept_latents.csv"), index=False)
    print(named.round(3).to_string(index=False))

    # saliency latents: top 10 by |training Spearman| with the fold-0 prospect score
    sal = []
    for j in np.argsort(-np.abs(rho_a))[:10]:
        order = np.argsort(-rm_b[j])
        sal.append({"latent": live[j], "score_spearman_train": rho_a[j], "score_spearman_heldout": rho_b[j],
                    "flagged_auroc_heldout": fa_b[j], "best_concept": int(np.argmax(auc_b[j])),
                    "best_concept_auroc": auc_b[j].max(),
                    "top_pos_markers": ";".join(RAW_FEATURES[i] for i in order[:3])})
    sal = pd.DataFrame(sal)
    sal.to_csv(os.path.join(args.dir, "pythia_features_saliency_latents.csv"), index=False)
    print(sal.round(3).to_string(index=False))

    # Pythia dims: top dims per concept (main job's correlations), blocks = dims grouped by best concept
    rd = pd.read_csv(os.path.join(args.dir, "pythia_interp_corr_concepts.csv"), index_col=0)
    best = rd.abs().idxmax(axis=1)
    blocks = (rd.abs().max(axis=1) >= 0.2).groupby(best).sum().rename("n_dims_abs_r_ge_0.2")
    top_dims = pd.DataFrame({c: rd[c].abs().sort_values(ascending=False).index[:5].tolist() for c in rd.columns}).T
    pd.concat([blocks, top_dims.add_prefix("top_dim_")], axis=1).to_csv(os.path.join(args.dir, "pythia_features_dim_blocks.csv"))

    # check: concept probe on the 12 rank-0 named latents vs 100 random sets of 12 live latents
    def probe(cols):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(Z[a][:, cols], concept[a])
        return balanced_accuracy_score(concept[b], clf.predict(Z[b][:, cols]))

    idx = {lat: i for i, lat in enumerate(live)}
    named_cols = [idx[l] for l in named[named["rank"] == 0].latent]
    rng = np.random.default_rng(0)
    rand = [probe(rng.choice(len(live), len(named_cols), replace=False)) for _ in range(100)]
    chk = pd.DataFrame([{"set": "named (1 per concept)", "bal_acc": probe(named_cols)},
                        {"set": "random 12, mean", "bal_acc": np.mean(rand)},
                        {"set": "random 12, 95th pct", "bal_acc": np.percentile(rand, 95)},
                        {"set": "all live latents", "bal_acc": probe(np.arange(len(live)))}])
    chk.to_csv(os.path.join(args.dir, "pythia_features_probe_check.csv"), index=False)
    print(chk.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
