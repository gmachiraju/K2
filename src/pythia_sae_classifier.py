"""
Larger SAE on Pythia-160m cell embeddings, and label-free rule-based patient classifiers built on it.

  1 SAE      TopK SAE (--latents, --k) with the AuxK dead-latent loss (Gao et al. 2024), trained on
             ALL cells without labels (GPU if available). Saved to outputs/pythia_sae<latents>.pt.
  2 features per sample, the fraction of its cells in which each latent is active ("latent
             composition"), for this SAE, the 1024-latent SAE (pythia_interp_sae.pt), and the
             prospector's 12 cell groups (label-informed reference).
  3 classify nested in the 5 sample-level folds used everywhere else (StratifiedKFold(5, shuffle,
             random_state=42) over samples sorted by id). Everything below is fit on training samples:
               l1      L1 logistic on all fractions; C by inner 5-fold CV (AUROC)
               rule-m  score = number of m conditions "fraction of latent j beyond t_j" that hold;
                       latents ranked by training AUROC, t_j at the training Youden point, direction
                       from training data; m in --rule-sizes
               tree    depth-2 decision tree (min 10 samples per leaf)
  4 name     every latent used by a rule: Pearson r with each raw marker and AUROC for each cell group
             (all cells; descriptive)

Pythia and the SAEs never see labels, so sae* features are label-free; the 12 groups come from the
label-informed encoder. Writes outputs/pythia_sae_classifier_{results,rules,rule_latents}.csv and
outputs/pythia_sae_sample_fractions.npz.

Usage: python src/pythia_sae_classifier.py [--latents 8192 --k 32 --epochs 10]
       python src/pythia_sae_classifier.py --resume --min-active 0.01 --tag _active1pct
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
from pythia_interpretability import N_CONCEPTS, TopKSAE, _corr

OUT = rvs.DEFAULT_OUTPUTS_DIR


def train_sae_auxk(X, m, k, epochs, device, batch=4096, lr=2e-4, aux_k=512, aux_coef=1 / 32, dead_cells=200_000, seed=0):
    """TopK SAE + AuxK: latents silent for `dead_cells` cells reconstruct the residual via their top aux_k."""
    import torch

    torch.manual_seed(seed)
    sae = TopKSAE(X.shape[1], m, k, seed)
    for p_ in sae.params:
        p_.data = p_.data.to(device)
    sae.b_d.data = X.mean(0, dtype=torch.float32)  # X may be stored fp16 on the GPU (cell SAEs); math in fp32
    opt = torch.optim.Adam(sae.params, lr=lr)
    since = torch.zeros(m, device=device)  # cells since each latent last fired
    mean = X.mean(0, dtype=torch.float32)  # chunked: a full centered copy of X doesn't fit next to X on an 11 GB GPU
    var = sum(((X[i:i + 65536].float() - mean) ** 2).sum() for i in range(0, len(X), 65536)) / len(X)
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=device)
        tot, n = 0.0, 0
        for i in range(0, len(X), batch):
            x = X[perm[i:i + batch]].float()
            pre = torch.relu((x - sae.b_d) @ sae.W_e.T + sae.b_e)
            top = torch.topk(pre, k, dim=1)
            z = torch.zeros_like(pre).scatter(1, top.indices, top.values)
            xhat = sae.decode(z)
            loss = ((xhat - x) ** 2).sum(1).mean()
            fired = (z > 0).any(0)
            since = torch.where(fired, torch.zeros_like(since), since + len(x))
            dead = since > dead_cells
            if dead.any():
                ka = min(aux_k, int(dead.sum()))
                pa = torch.topk(pre * dead, ka, dim=1)
                za = torch.zeros_like(pre).scatter(1, pa.indices, pa.values)
                e = (x - xhat).detach()
                loss = loss + aux_coef * ((za @ sae.W_d.T - e) ** 2).sum(1).mean() / (e ** 2).sum(1).mean().clamp_min(1e-8)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.W_d.data /= sae.W_d.data.norm(dim=0, keepdim=True)
            tot += ((xhat - x) ** 2).sum().item()
            n += len(x)
        print(f"  epoch {ep}: FVU {tot / n / var.item():.4f}, dead latents {dead.float().mean().item():.2%}", flush=True)
    return sae


def sample_fractions(sae, X, cell_sample, n_samples, device, batch=8192, transform=lambda x: x):
    """(n_samples, m) fraction of each sample's cells in which each latent is active."""
    import torch

    m = sae.W_d.shape[1]
    F = torch.zeros(n_samples, m, device=device)
    cs = torch.as_tensor(cell_sample, device=device)
    with torch.no_grad():
        for i in range(0, len(X), batch):
            F.index_add_(0, cs[i:i + batch], (sae.encode(transform(X[i:i + batch])) > 0).float())
    counts = torch.bincount(cs, minlength=n_samples).clamp_min(1)
    return (F / counts[:, None]).cpu().numpy()


def fit_rule(F, y, m):
    """m latents by training AUROC; thresholds at the training Youden point. Returns (cols, signs, thresholds)."""
    from sklearn.metrics import roc_auc_score, roc_curve

    var = F.std(0) > 0
    auc = np.full(F.shape[1], 0.5)
    auc[var] = [roc_auc_score(y, F[:, j]) for j in np.flatnonzero(var)]
    cols = np.argsort(-np.abs(auc - 0.5))[:m]
    signs = np.where(auc[cols] >= 0.5, 1.0, -1.0)
    thr = []
    for j, s in zip(cols, signs):
        fpr, tpr, t = roc_curve(y, s * F[:, j])
        thr.append(t[np.argmax(tpr - fpr)])
    return cols, signs, np.array(thr)


def rule_score(F, cols, signs, thr):
    return (signs * F[:, cols] >= thr).sum(1)


def _self_check():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    F = rng.random((100, 20))
    F[:, 7] = 0.2 * y + 0.1 * rng.random(100)  # planted latent, higher in class 1
    F[:, 3] = 0.5 - 0.2 * y + 0.1 * rng.random(100)  # planted latent, lower in class 1
    cols, signs, thr = fit_rule(F[::2], y[::2], 2)
    assert set(cols) == {3, 7} and dict(zip(cols, signs)) == {7: 1.0, 3: -1.0}, (cols, signs)
    assert roc_auc_score(y[1::2], rule_score(F[1::2], cols, signs, thr)) > 0.95


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", type=int, default=8192)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--rule-sizes", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--resume", action="store_true", help="load outputs/pythia_sae<latents>.pt instead of training")
    p.add_argument("--min-active", type=float, default=0.0,
                   help="SAE latents eligible only if active in >= this mean fraction of cells over training samples")
    p.add_argument("--tag", default="", help="suffix for the classifier output CSVs")
    args = p.parse_args()
    _self_check()

    import torch
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    from utils import deserialize, deserialize_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    label_dict = deserialize(rvs.DEFAULT_LABEL_DICT)
    model = deserialize_model(rvs.DEFAULT_K2MODEL_PATH)
    counts = pp.load_counts(rvs.DEFAULT_GRAPHS_DIR, rvs.DEFAULT_K2MODEL_PATH, 1,
                            os.path.join(OUT, "prospect_neighbor_counts.pkl"))
    sids, X_sprite, y = pp.check_against_saved_model(counts, model, label_dict,
                                                     deserialize(os.path.join(OUT, "labelfree_salient_masks.obj")))
    values, obs = rss.load_values("c2s:pythia-160m")
    raw, raw_obs = rss.load_values("raw34d")
    key = pd.MultiIndex.from_frame(obs[["sample_id", "node"]])
    raw = raw[pd.MultiIndex.from_frame(raw_obs[["sample_id", "node"]]).get_indexer(key)]
    concept = counts.set_index(["sample_id", "node"]).loc[key, "concept"].to_numpy()
    cell_sample = pd.Index(sids).get_indexer(obs["sample_id"])
    assert (cell_sample >= 0).all()
    del raw_obs
    print(f"{len(values)} cells, {values.shape[1]} dims", flush=True)

    # 1: large SAE on all cells (standardized as for the 1024-latent SAE)
    mu, sd = values.mean(0), values.std(0) + 1e-6
    X = torch.tensor((values - mu) / sd, dtype=torch.float32, device=device)
    del values
    tag = f"sae{args.latents}"
    path = os.path.join(OUT, f"pythia_{tag}.pt")
    if args.resume:
        ck_big = torch.load(path, weights_only=False)
        sae = TopKSAE(*ck_big["params"][0].shape, ck_big["k"])
        for p_, v in zip(sae.params, ck_big["params"]):
            p_.data = v.to(device)
    else:
        sae = train_sae_auxk(X, args.latents, args.k, args.epochs, device)
        torch.save({"params": [t.detach().cpu() for t in sae.params], "k": args.k, "mu": mu, "sd": sd}, path)

    # 2: per-sample latent composition for both SAEs; cell-group composition as the reference
    ck = torch.load(os.path.join(OUT, "pythia_interp_sae.pt"), weights_only=False)
    small = TopKSAE(*ck["params"][0].shape, ck["k"])
    for p_, v in zip(small.params, ck["params"]):
        p_.data = v.to(device)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    to_small = lambda x: (x * t(sd) + t(mu) - t(ck["mu"])) / t(ck["sd"])  # re-standardize for the 1024-latent SAE
    feats = {tag: sample_fractions(sae, X, cell_sample, len(sids), device),
             "sae1024": sample_fractions(small, X, cell_sample, len(sids), device, transform=to_small),
             "groups": np.stack([np.bincount(cell_sample[concept == c], minlength=len(sids)) for c in range(N_CONCEPTS)], 1)
             / np.bincount(cell_sample, minlength=len(sids))[:, None]}
    np.savez_compressed(os.path.join(OUT, "pythia_sae_sample_fractions.npz"), sids=np.asarray(sids), y=y, **feats)

    # 3: nested classifiers
    rows, rules = [], []
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X_sprite, y)):
        for name, F_all in feats.items():
            keep = np.arange(F_all.shape[1])
            if name.startswith("sae") and args.min_active > 0:  # label-free filter, training samples only
                keep = np.flatnonzero(F_all[tr].mean(0) >= args.min_active)
            F = F_all[:, keep]
            base = {"fold": fold, "features": name, "n_eligible": len(keep)}
            l1 = make_pipeline(StandardScaler(), LogisticRegressionCV(
                Cs=10, cv=StratifiedKFold(5, shuffle=True, random_state=0), penalty="l1", solver="liblinear",
                scoring="roc_auc", max_iter=2000)).fit(F[tr], y[tr])
            rows.append({**base, "model": "l1", "auroc": roc_auc_score(y[te], l1.predict_proba(F[te])[:, 1]),
                         "n_features_used": int((l1[-1].coef_ != 0).sum())})
            tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=0).fit(F[tr], y[tr])
            rows.append({**base, "model": "tree", "auroc": roc_auc_score(y[te], tree.predict_proba(F[te])[:, 1]),
                         "n_features_used": int((tree.tree_.feature >= 0).sum())})
            for msz in args.rule_sizes:
                if msz > F.shape[1]:
                    continue
                cols, signs, thr = fit_rule(F[tr], y[tr], msz)
                s_te = rule_score(F[te], cols, signs, thr)
                rows.append({**base, "model": f"rule-{msz}", "auroc": roc_auc_score(y[te], s_te),
                             "bal_acc_majority": balanced_accuracy_score(y[te], s_te >= np.ceil(msz / 2)),
                             "n_features_used": msz})
                rules += [{"fold": fold, "features": name, "m": msz, "latent": int(keep[c]),
                           "direction": "higher in class 1" if s_ > 0 else "lower in class 1", "threshold": t_}
                          for c, s_, t_ in zip(cols, signs, thr)]
        print(pd.DataFrame(rows)[lambda d: d.fold == fold].round(3).to_string(index=False), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, f"pythia_sae_classifier_results{args.tag}.csv"), index=False)
    rules = pd.DataFrame(rules)
    rules.to_csv(os.path.join(OUT, f"pythia_sae_classifier_rules{args.tag}.csv"), index=False)
    print(res.groupby(["features", "model"]).auroc.agg(["mean", "std"]).round(3).to_string())

    # 4: name the latents that rules use (descriptive, all cells)
    from pythia_features import auroc_cols

    named = []
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(X), min(200_000, len(X)), replace=False))
    for name, enc, tf in ((tag, sae, lambda x: x), ("sae1024", small, to_small)):
        lat = sorted(rules[rules.features == name].latent.unique())
        if not lat:
            continue
        with torch.no_grad():  # batched: a full (200k, latents) code matrix doesn't fit an 11 GB GPU
            Z = np.concatenate([enc.encode(tf(X[sub[i:i + 8192]]))[:, lat].cpu().numpy()
                                for i in range(0, len(sub), 8192)])
        r = _corr(Z, raw[sub])
        auc = np.stack([auroc_cols(Z, concept[sub] == c) for c in range(N_CONCEPTS)], 1)
        n_folds = rules[rules.features == name].groupby("latent").fold.nunique()
        for i, j in enumerate(lat):
            o = np.argsort(-np.abs(r[i]))[:4]
            named.append({"features": name, "latent": j, "folds_used": int(n_folds[j]), "frac_cells_active": (Z[:, i] > 0).mean(),
                          "best_group": int(auc[i].argmax()), "best_group_auroc": auc[i].max(),
                          "top_markers": ";".join(f"{RAW_FEATURES[q]}({r[i, q]:+.2f})" for q in o)})
    named = pd.DataFrame(named).sort_values(["features", "folds_used"], ascending=[True, False])
    named.to_csv(os.path.join(OUT, f"pythia_sae_classifier_rule_latents{args.tag}.csv"), index=False)
    print(named.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
