"""
Cell-level TopK + AuxK SAEs on batch-independent Pythia cell embeddings (pythia_token_sae.py embed: last layer, mean
over gene words), trained on LuCA only, our cells only, or both (TODO 21). Per --fmt (A: raw-ranked panel sentences,
tag nophospho; B: z-scored above-mean, tag nophospho-zpos) and training set (--data atlas,ours,mixed; mixed = all cells
of both, ~50/50 by cell count), one SAE per size in --sizes, inputs standardized per dimension with the training set's
mean / s.d. (stored; the same transform is applied to both datasets afterwards). Then, as for the token SAEs:
  annotate  all atlas cells: per latent, firing rate and the atlas cell types it is enriched in
            -> outputs/pythia_cell_sae_<m><run>_atlas_annot.csv (top_genes left empty: no gene words here)
  apply     our cells -> sparse per-cell activations, outputs/pythia_cell_sae_<m><run>_<tag>_cells.npz (no argmax
            marker), read by token_sae_features.py --prefix pythia_cell_sae
run = _cell<data><fmt>, e.g. _cellmixedB.

Usage: python src/pythia_cell_sae.py --fmt B [--data atlas,ours,mixed --sizes 8192,32768 --epochs 10]
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
EMB = "/oak/stanford/groups/paragm/gautam/c2s_embs"
TAGS = {"A": "nophospho", "B": "nophospho-zpos"}


def encode_sparse(sae, X, mu, sd, device, batch=8192):
    """Standardize, encode in batches; CSR pieces (indptr, col, val) of the k active latents per row."""
    import torch

    cols, vals, indptr = [], [], [0]
    mu_t, sd_t = (torch.tensor(v, device=device, dtype=torch.float32) for v in (mu, sd))
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = (torch.tensor(X[i:i + batch], device=device, dtype=torch.float32) - mu_t) / sd_t
            z = sae.encode(x)
            r, c = torch.nonzero(z, as_tuple=True)
            cols.append(c.int().cpu().numpy())
            vals.append(z[r, c].half().cpu().numpy())
            indptr += (indptr[-1] + np.cumsum(np.bincount(r.cpu().numpy(), minlength=len(x)))).tolist()
    return np.array(indptr, dtype=np.int64), np.concatenate(cols), np.concatenate(vals)


def enrichment(indptr, col, cell_type, m):
    """Per latent: overall firing rate and 'type(4.4x);...' for its top-3 cell types by rate / overall rate."""
    cts, ct_idx = np.unique(cell_type, return_inverse=True)
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    counts = np.zeros((len(cts), m))
    np.add.at(counts, (ct_idx[rows], col), 1)
    n_ct = np.bincount(ct_idx, minlength=len(cts))[:, None]
    overall = counts.sum(0) / len(cell_type)
    enr = (counts / n_ct) / np.maximum(overall, 1e-9)
    top = []
    for j in range(m):
        o = np.argsort(-enr[:, j])[:3]
        top.append(";".join(f"{cts[i]}({enr[i, j]:.1f}x)" for i in o if counts[i, j] > 0))
    return overall, top


def _self_check():
    ip = np.array([0, 2, 3, 5])
    col = np.array([0, 1, 1, 0, 1])
    ov, top = enrichment(ip, col, np.array(["a", "b", "a"]), 3)
    assert np.allclose(ov, [2 / 3, 1, 0]) and top[0].startswith("a(1.5x)") and top[2] == ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fmt", choices=["A", "B"], required=True)
    p.add_argument("--data", default="atlas,ours,mixed")
    p.add_argument("--sizes", default="8192,32768")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    args = p.parse_args()
    _self_check()

    import pandas as pd
    import torch

    from pythia_sae_classifier import train_sae_auxk

    dev = "cuda"
    lock = os.path.join(OUT, f".pythia_cell_sae_{args.fmt}.lock")  # 2 queued copies per format (11-29): first one wins
    try:
        os.mkdir(lock)
    except FileExistsError:
        sys.exit(f"{lock} exists: another job has this format (remove the dir to rerun)")  # exit 1, so afterok holds
    tag = TAGS[args.fmt]
    a = np.load(os.path.join(EMB, f"pythia_cell_L12_atlas_{tag}.npz"))
    o = np.load(os.path.join(EMB, f"pythia_cell_L12_ours_{tag}.npz"))
    Xa, ct = a["emb"], a["cell_type"]
    Xo = o["emb"]
    ok = ~np.isnan(Xo).any(1)  # cells with no expressed marker have no embedding
    print(f"atlas {Xa.shape}, ours {Xo.shape} ({(~ok).sum()} without markers)", flush=True)

    for data in args.data.split(","):
        run = f"_cell{data}{args.fmt}"
        Xtr = {"atlas": Xa, "ours": Xo[ok], "mixed": None}[data]
        if data == "mixed":
            Xtr = np.concatenate([Xa, Xo[ok]])
        X = torch.tensor(Xtr, dtype=torch.float16, device=dev)  # fp16 (as saved): mixed 2.7M x 768 = 4 GB; fits 11 GB GPUs
        del Xtr
        S = sum(X[i:i + 65536].double().sum(0) for i in range(0, len(X), 65536))
        Q = sum((X[i:i + 65536].double() ** 2).sum(0) for i in range(0, len(X), 65536))
        mu_t = S / len(X)
        sd_t = (Q / len(X) - mu_t ** 2).clamp_min(0).sqrt() + 1e-6
        for i in range(0, len(X), 65536):  # standardize in fp32, store fp16
            X[i:i + 65536] = ((X[i:i + 65536].double() - mu_t) / sd_t).half()
        mu, sd = mu_t.float().cpu().numpy(), sd_t.float().cpu().numpy()
        for m in (int(s) for s in args.sizes.split(",")):
            print(f"=== {m}{run}: train on {len(X):,} cells", flush=True)
            sae = train_sae_auxk(X, m, args.k, args.epochs, dev)
            pre = os.path.join(OUT, f"pythia_cell_sae_{m}{run}")
            torch.save({"params": [t.detach().cpu() for t in sae.params], "k": args.k, "mu": mu, "sd": sd,
                        "data": data, "fmt": args.fmt, "n_train": len(X)}, pre + ".pt")

            ip, col, _ = encode_sparse(sae, Xa, mu, sd, dev)
            overall, top = enrichment(ip, col, ct, m)
            pd.DataFrame({"latent": np.arange(m), "frac_cells_firing": overall, "top_cell_types": top,
                          "top_genes": ""}).to_csv(pre + "_atlas_annot.csv", index=False)
            print(f"  annotated {len(Xa):,} atlas cells; live {(overall > 0).sum()}/{m}, "
                  f">=0.1%: {(overall >= 0.001).sum()}", flush=True)

            ip_ok, col_o, val_o = encode_sparse(sae, Xo[ok], mu, sd, dev)
            n_per = np.zeros(len(Xo), dtype=np.int64)  # cells without markers -> empty rows
            n_per[ok] = np.diff(ip_ok)
            ip_all = np.concatenate([[0], np.cumsum(n_per)])
            np.savez_compressed(pre + f"_{tag}_cells.npz", sample_id=o["sample_id"], node=o["node"], indptr=ip_all,
                                col=col_o, max_act=val_o, n_latents=m, markers=np.array(o["features"]))
            print(f"  applied to {ok.sum():,} of our cells; nnz/cell {len(col_o) / ok.sum():.1f}", flush=True)
        del X
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
