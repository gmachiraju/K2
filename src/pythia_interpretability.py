"""
Reading Pythia-160m cell embeddings through the prospector (WORKLOG 2026-10-28, 10-29 ideas 1-5).
The prospector's 12 concepts (KMeans on the SPACE-GM encoder) and its kernel give named, spatial
structure; Pythia's 768 dims have none. Each analysis asks how much of that structure Pythia holds:
  1 probe  Pythia -> concept (12-way); vs raw markers, the 10-marker sentences, and the encoder
  2 probe  Pythia -> fold-kernel prospect score (ridge) and -> flagged (score > 0); vs concept-only
  3 CKA    Pythia vs encoder 512d (label-informed) and vs raw markers, overall and within concept
  4 blocks Pearson r of every Pythia dim with each concept indicator and each raw marker
  5 SAE    TopK sparse autoencoder on Pythia; each latent scored against concepts, markers, score
Cells: up to --per-sample cells per sample (seeded). Probes use the same 5 sample-level folds as
run_symmetric_saliency.py (kernel refit on training samples); test cells come from held-out samples.
The SAE is label-free, so it trains on every sampled cell; its score associations use fold-0's
kernel and are measured on fold-0's held-out samples only.

Usage: python src/pythia_interpretability.py [--per-sample 400] [--sae-latents 1024 --sae-k 32]
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

import prospect_population as pp
import run_symmetric_saliency as rss
import run_verifier_suite as rvs
from prospector_evidence import RAW_FEATURES

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
N_CONCEPTS = 12
# name -> run_symmetric_saliency source; "encoder" is label-informed (patient class injected in training)
PROBE_SOURCES = {"raw34d": "raw34d", "pythia": "c2s:pythia-160m", "pythia-shortlist": "c2s:pythia-160m-shortlist",
                 **{f"pythia-rand{i}": f"c2s:pythia-160m-rand{i}" for i in range(3)}, "encoder": "emb512d"}


def linear_cka(X, Y):
    """Linear CKA (Kornblith et al. 2019) between row-aligned X, Y."""
    X, Y = X - X.mean(0), Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def _self_check():
    import torch

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    assert np.isclose(linear_cka(X, X), 1) and np.isclose(linear_cka(X, X @ Q * 3), 1), "CKA not rotation/scale invariant"
    assert linear_cka(X, rng.normal(size=(200, 6))) < 0.2, "CKA of independent data should be small"
    sae = TopKSAE(6, 8, 2)
    assert ((sae.encode(torch.tensor(X, dtype=torch.float32)) != 0).sum(1) <= 2).all(), "TopK kept > k latents"


class TopKSAE:
    """x -> z = TopK(ReLU(W_e (x - b_d) + b_e)) -> x_hat = W_d z + b_d, with unit-norm decoder columns."""

    def __init__(self, d, m, k, seed=0):
        import torch

        g = torch.Generator().manual_seed(seed)
        self.k = k
        W = torch.randn(d, m, generator=g)
        self.W_d = torch.nn.Parameter(W / W.norm(dim=0, keepdim=True))
        self.W_e = torch.nn.Parameter(self.W_d.detach().T.clone())
        self.b_e = torch.nn.Parameter(torch.zeros(m))
        self.b_d = torch.nn.Parameter(torch.zeros(d))
        self.params = [self.W_d, self.W_e, self.b_e, self.b_d]

    def encode(self, x):
        import torch

        a = torch.relu((x - self.b_d) @ self.W_e.T + self.b_e)
        top = torch.topk(a, self.k, dim=1)
        return torch.zeros_like(a).scatter(1, top.indices, top.values)

    def decode(self, z):
        return z @ self.W_d.T + self.b_d


def train_sae(X, m, k, epochs, batch=1024, lr=1e-3, seed=0):
    import torch

    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    sae = TopKSAE(X.shape[1], m, k, seed)
    sae.b_d.data = Xt.mean(0)
    opt = torch.optim.Adam(sae.params, lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            x = Xt[perm[i:i + batch]]
            loss = ((sae.decode(sae.encode(x)) - x) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.W_d.data /= sae.W_d.data.norm(dim=0, keepdim=True)
        with torch.no_grad():
            Z = sae.encode(Xt)
            fvu = (((sae.decode(Z) - Xt) ** 2).sum() / ((Xt - Xt.mean(0)) ** 2).sum()).item()
        print(f"  SAE epoch {ep}: fraction of variance unexplained {fvu:.3f}, "
              f"dead latents {(Z.sum(0) == 0).float().mean().item():.2%}", flush=True)
    with torch.no_grad():
        return sae, sae.encode(Xt).numpy(), fvu


def _corr(A, B):
    """Pearson r between every column of A and every column of B -> (A.shape[1], B.shape[1])."""
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return A.T @ B / len(A)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-sample", type=int, default=400)
    p.add_argument("--cka-cells", type=int, default=20000)
    p.add_argument("--sae-latents", type=int, default=1024)
    p.add_argument("--sae-k", type=int, default=32)
    p.add_argument("--sae-epochs", type=int, default=20)
    p.add_argument("--output-dir", default=OUT_DIR)
    p.add_argument("--pythia", default="c2s:pythia-160m", choices=[s for s in rss.ALL_SOURCES if "pythia-160m" in s],
                   help="source used as 'pythia' in all analyses (e.g. the fixed-input re-embeddings)")
    args = p.parse_args()
    PROBE_SOURCES["pythia"] = args.pythia
    for k in [k for k in PROBE_SOURCES if k.startswith("pythia-")]:  # 10-marker sentences in the same format
        PROBE_SOURCES[k] = args.pythia + k[len("pythia"):]
        if "-clean-" in args.pythia:  # no marker-subset sentences were re-embedded cleanly
            del PROBE_SOURCES[k]
            continue
        assert PROBE_SOURCES[k] in rss.ALL_SOURCES, f"no source {PROBE_SOURCES[k]}"
    _self_check()

    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from utils import deserialize, deserialize_model

    label_dict = deserialize(rvs.DEFAULT_LABEL_DICT)
    model = deserialize_model(rvs.DEFAULT_K2MODEL_PATH)
    counts = pp.load_counts(rvs.DEFAULT_GRAPHS_DIR, rvs.DEFAULT_K2MODEL_PATH, 1,
                            os.path.join(OUT_DIR, "prospect_neighbor_counts.pkl"))
    sids, X_sprite, y = pp.check_against_saved_model(counts, model, label_dict,
                                                     deserialize(os.path.join(OUT_DIR, "labelfree_salient_masks.obj")))
    rng = np.random.default_rng(0)
    pick = np.sort(np.concatenate([rng.choice(ix, min(len(ix), args.per_sample), replace=False)
                                   for ix in counts.groupby("sample_id").indices.values()]))
    cells = counts.iloc[pick].reset_index(drop=True)
    concept = cells["concept"].to_numpy()
    key = pd.MultiIndex.from_frame(cells[["sample_id", "node"]])
    print(f"{len(cells)} cells from {cells.sample_id.nunique()} samples")

    feats = {}
    for name, src in PROBE_SOURCES.items():
        values, obs = rss.load_values(src)
        idx = pd.MultiIndex.from_frame(obs[["sample_id", "node"]]).get_indexer(key)
        assert (idx >= 0).all(), f"{name}: sampled cells missing"
        feats[name] = values[idx].astype(np.float32)
        del values, obs
        print(f"  {name}: {feats[name].shape}", flush=True)

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X_sprite, y))
    cell_sample = pd.Index(sids).get_indexer(cells["sample_id"])
    onehot = np.eye(N_CONCEPTS)[concept]
    rows, fold0 = [], None
    for fold, (tr, te) in enumerate(folds):
        B = pp.fit_inferential_kernel(X_sprite[tr], y[tr], model.hparams["alpha"], model.hparams["tau"])
        score = np.asarray(pp.cell_scores(counts, B))[pick]
        a, b = np.isin(cell_sample, tr), np.isin(cell_sample, te)
        if fold == 0:
            fold0 = (score, b)
        inputs = {**feats, "concept-only": onehot}
        for name, X in inputs.items():
            row = {"fold": fold, "source": name}
            if name != "concept-only":  # 1: concept probe
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X[a], concept[a])
                P = clf.predict_proba(X[b])
                row["concept_bal_acc"] = balanced_accuracy_score(concept[b], clf.classes_[P.argmax(1)])
                row["concept_macro_auroc"] = roc_auc_score(concept[b], P, multi_class="ovr", labels=clf.classes_)
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 7))).fit(X[a], score[a])
            pred = reg.predict(X[b])  # 2: prospect-score probe
            row["score_r2"], row["score_spearman"] = r2_score(score[b], pred), spearmanr(score[b], pred)[0]
            flg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X[a], score[a] > 0)
            row["flagged_auroc"] = roc_auc_score(score[b] > 0, flg.predict_proba(X[b])[:, 1])
            rows.append(row)
            print(f"  fold {fold} {name:16s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()
                                                          if k not in ("fold", "source")), flush=True)
    probes = pd.DataFrame(rows)
    probes.to_csv(os.path.join(args.output_dir, "pythia_interp_probes.csv"), index=False)
    print(probes.groupby("source").mean(numeric_only=True).drop(columns="fold").round(3).to_string())

    # 3: CKA, overall and within each concept (subsampled cells)
    sub = rng.choice(len(cells), min(args.cka_cells, len(cells)), replace=False)
    cka = []
    for other in ("encoder", "raw34d"):
        cka.append({"pair": f"pythia~{other}", "concept": "all", "cka": linear_cka(feats["pythia"][sub], feats[other][sub])})
        for c in range(N_CONCEPTS):
            s = sub[concept[sub] == c]
            cka.append({"pair": f"pythia~{other}", "concept": c, "n": len(s),
                        "cka": linear_cka(feats["pythia"][s], feats[other][s])})
    cka.append({"pair": "raw34d~encoder", "concept": "all", "cka": linear_cka(feats["raw34d"][sub], feats["encoder"][sub])})
    pd.DataFrame(cka).to_csv(os.path.join(args.output_dir, "pythia_interp_cka.csv"), index=False)

    # 4: Pythia dim x concept / marker correlations
    Xp = feats["pythia"]
    pd.DataFrame(_corr(Xp, onehot), columns=[f"concept_{c}" for c in range(N_CONCEPTS)]).rename_axis("dim").to_csv(
        os.path.join(args.output_dir, "pythia_interp_corr_concepts.csv"))
    pd.DataFrame(_corr(Xp, feats["raw34d"]), columns=RAW_FEATURES).rename_axis("dim").to_csv(
        os.path.join(args.output_dir, "pythia_interp_corr_markers.csv"))

    # 5: TopK SAE on Pythia (label-free), latents scored against concepts, markers, fold-0 score
    mu, sd = Xp.mean(0), Xp.std(0) + 1e-6
    sae, Z, fvu = train_sae((Xp - mu) / sd, args.sae_latents, args.sae_k, args.sae_epochs)
    score0, held0 = fold0
    live = np.flatnonzero((Z != 0).any(0))
    lat = []
    for j in live:
        z = Z[:, j]
        auc = [roc_auc_score(concept == c, z) for c in range(N_CONCEPTS)]
        r_mark = _corr(z[:, None], feats["raw34d"])[0]
        lat.append({"latent": j, "frac_active": (z > 0).mean(), "best_concept": int(np.argmax(auc)),
                    "best_concept_auroc": max(auc), "best_marker": RAW_FEATURES[int(np.argmax(np.abs(r_mark)))],
                    "best_marker_r": r_mark[np.argmax(np.abs(r_mark))],
                    "score_spearman_heldout": spearmanr(z[held0], score0[held0])[0],
                    "flagged_auroc_heldout": roc_auc_score(score0[held0] > 0, z[held0])})
    lat = pd.DataFrame(lat)
    lat.to_csv(os.path.join(args.output_dir, "pythia_interp_sae_latents.csv"), index=False)
    import torch

    torch.save({"params": [t.detach() for t in sae.params], "k": args.sae_k, "mu": mu, "sd": sd, "fvu": fvu,
                "pick": pick}, os.path.join(args.output_dir, "pythia_interp_sae.pt"))
    print(f"SAE: FVU {fvu:.3f}, live latents {len(live)}/{args.sae_latents}; "
          f"latents with best-concept AUROC > 0.9: {(lat.best_concept_auroc > 0.9).sum()}; "
          f"concepts covered by such a latent: {lat[lat.best_concept_auroc > 0.9].best_concept.nunique()}/12")


if __name__ == "__main__":
    main()
