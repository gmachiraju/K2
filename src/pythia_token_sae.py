"""
Token-level sparse autoencoder on Pythia-160m-c2s, trained on in-distribution transcriptomic sentences
(LuCA lung cancer atlas, Salcher et al. 2022), then applied to the CellDIVE cells.

Why token level: one pooled vector per cell supports few distinct features; one activation per gene word
per cell (200 per atlas cell) gives ~10^8 training vectors, enough for 10^4-10^5 latents.

  train     stream atlas cells -> top-200-gene sentences in cell2sentence's own prompt templates ->
            residual stream after --layer blocks, at the last token of each gene word -> TopK SAE with
            the AuxK dead-latent loss, trained online from a shuffled activation buffer (no activations
            stored). Saves outputs/pythia_token_sae_<latents>.pt.
  annotate  per latent, on --annot-cells atlas cells: firing rate, the gene words it fires on most, and
            the atlas cell types it is enriched in (outputs/pythia_token_sae_<latents>_atlas_annot.csv).
  apply     CellDIVE cells (sentences as in embed_c2s_batch: --top-features / --marker-transform) through
            the same layer and SAE; per cell, each latent's max activation over gene words, and which gene
            word it fired on (outputs/pythia_token_sae_<latents>_<tag>_cells.npz).
  embed     cell embeddings for cell-level SAEs (LuCA panel or our sentences): mean over the cell's gene words of
            the residual stream after --layer blocks, batch-independent (c2s_embs/pythia_cell_L<layer>_<data>_<tag>.npz).

Usage: python src/pythia_token_sae.py train --h5ad $SCRATCH/luca/luca_extended.h5ad --latents 32768
       python src/pythia_token_sae.py annotate --h5ad ... --latents 32768
       python src/pythia_token_sae.py apply --latents 32768 --tag nophospho --top-features AKT,...
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np

from pythia_interpretability import TopKSAE

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
MODEL = "vandijklab/pythia-160m-c2s"
PROMPTS = "/oak/stanford/groups/paragm/gautam/envs/c2sentence/lib/python3.10/site-packages/cell2sentence/prompts/single_cell_cell_type_prediction_prompts.json"


def build_prompt(genes, template):
    """Prompt string and the (start, end) character span of each gene word in it."""
    sent = " ".join(genes)
    prompt = template.format(num_genes=len(genes), organism="Homo sapiens", cell_sentence=sent)
    off = prompt.index("Cell sentence: ") + len("Cell sentence: ")
    assert prompt[off:off + len(sent)] == sent
    spans, pos = [], off
    for g in genes:
        spans.append((pos, pos + len(g)))
        pos += len(g) + 1
    return prompt, spans


def gene_token_index(offsets, spans):
    """Index of the last token ending inside each gene span (offsets: (n_tokens, 2) char offsets)."""
    ends = np.asarray(offsets)[:, 1]
    idx = np.searchsorted(ends, [e for _, e in spans], side="left")
    return np.minimum(idx, len(ends) - 1)


class Activations:
    """Pythia truncated after `layer` blocks; returns the residual stream at each gene word's last token."""

    def __init__(self, layer, device, cache_dir):
        import torch
        from transformers import AutoTokenizer, GPTNeoXForCausalLM

        os.environ.setdefault("HF_HOME", os.path.join(cache_dir, "hf_home"))
        self.tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=cache_dir)
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        m = GPTNeoXForCausalLM.from_pretrained(MODEL, cache_dir=cache_dir, torch_dtype=torch.float16).to(device).eval()
        # keep one extra block: hidden_states[layer] is then that block's input, i.e. the raw residual stream
        # after `layer` blocks (with exactly `layer` blocks, the last entry is after the final layer norm)
        m.gpt_neox.layers = m.gpt_neox.layers[: layer + 1]
        self.model, self.layer, self.device = m.gpt_neox, layer, device

    def __call__(self, prompts, spans_list, max_len=1024):
        import torch

        enc = self.tok(prompts, return_offsets_mapping=True, padding=True, truncation=True, max_length=max_len,
                       return_tensors="pt")
        with torch.no_grad():
            h = self.model(input_ids=enc["input_ids"].to(self.device), attention_mask=enc["attention_mask"].to(self.device),
                           output_hidden_states=True).hidden_states[self.layer]
        out = []
        for b, spans in enumerate(spans_list):
            n = int(enc["attention_mask"][b].sum())  # right padding: real tokens first
            off = enc["offset_mapping"][b][:n].numpy()
            keep = [s for s in spans if s[1] <= off[-1, 1]]  # drop gene words cut off by truncation
            out.append(h[b, torch.as_tensor(gene_token_index(off, keep), device=self.device)].float())
        return out


def _h5_categorical(f, path):
    g = f[path]
    cats = g["categories"][:].astype(str)
    return cats[g["codes"][:]]


def atlas_batches(h5ad, n_genes, batch, max_cells, seed=0, block=512, obs_cols=("cell_type",), panel=None,
                  zstats=None):
    """
    Yield (prompts, spans, obs DataFrame, gene lists) for atlas cells: top-n_genes by expression, ties random.
    zstats (atlas_zstats): rank by per-gene atlas z-score instead, keeping only above-mean genes (mirrors our variant B).
    Reads the CSR matrix with h5py (anndata's backed mode pulls far too much into memory here), in random
    blocks of `block` consecutive cells; the SAE's shuffled buffer mixes blocks.
    """
    import h5py
    import pandas as pd

    f = h5py.File(h5ad, "r")
    names = _h5_categorical(f, "var/feature_name")
    ok = ~np.char.startswith(names, "ENSG")  # cell sentences use gene symbols
    if panel:  # panel-restricted sentences: rank only these genes (our CellDIVE panel's gene symbols)
        missing = set(panel) - set(names)
        assert not missing, f"panel genes not in atlas: {missing}"
        ok &= np.isin(names, panel)
    obs = pd.DataFrame({c: _h5_categorical(f, f"obs/{c}") for c in obs_cols})
    indptr = f["X/indptr"][:]
    n = len(indptr) - 1
    templates = json.load(open(PROMPTS))["model_input"]
    rng, prng = np.random.default_rng(seed), random.Random(seed)
    starts = rng.permutation(np.arange(0, n, block))
    done = 0
    for s0 in starts:
        e0 = min(s0 + block, n)
        lo, hi = indptr[s0], indptr[e0]
        data, idx = f["X/data"][lo:hi], f["X/indices"][lo:hi]
        prompts, spans, genes_all, rows = [], [], [], []
        for r in range(s0, e0):
            a, b = indptr[r] - lo, indptr[r + 1] - lo
            cols, vals = idx[a:b], data[a:b]
            m = ok[cols] & (vals > 0)
            cols, vals = cols[m], vals[m]
            perm = rng.permutation(len(cols))
            cols, vals = cols[perm], vals[perm]
            if zstats is not None and len(cols):  # B-style: atlas z-score per gene, above-mean genes ranked by z
                z = (vals - zstats["mu"][cols]) / zstats["sd"][cols]
                keep = z > 0 if (z > 0).any() else z == z.max()  # none above mean: keep the highest, as for our cells
                cols, vals = cols[keep], z[keep]
            genes = names[cols[np.argsort(-vals, kind="stable")][:n_genes]].tolist()
            if not genes:
                continue
            p, sp = build_prompt(genes, prng.choice(templates))
            prompts.append(p), spans.append(sp), genes_all.append(genes), rows.append(r)
        o = obs.iloc[rows]
        for j in range(0, len(prompts), batch):
            yield prompts[j:j + batch], spans[j:j + batch], o.iloc[j:j + batch], genes_all[j:j + batch]
        done += e0 - s0
        if max_cells and done >= max_cells:
            return


def atlas_zstats(h5ad, panel, cache=None):
    """Per-column mean / s.d. over all atlas cells (zeros included) for the panel genes' columns; NaN elsewhere."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return {"mu": z["mu"], "sd": z["sd"]}
    import h5py

    f = h5py.File(h5ad, "r")
    names = _h5_categorical(f, "var/feature_name")
    cols = np.flatnonzero(np.isin(names, panel))
    lut = np.full(len(names), -1)
    lut[cols] = np.arange(len(cols))
    n = len(f["X/indptr"]) - 1
    S, Q = np.zeros(len(cols)), np.zeros(len(cols))
    D, I = f["X/data"], f["X/indices"]
    for lo in range(0, len(D), 100_000_000):
        i = lut[I[lo:lo + 100_000_000]]
        d = D[lo:lo + 100_000_000].astype(np.float64)
        m = i >= 0
        S += np.bincount(i[m], weights=d[m], minlength=len(cols))
        Q += np.bincount(i[m], weights=d[m] ** 2, minlength=len(cols))
    mu, sd = np.full(len(names), np.nan), np.full(len(names), np.nan)
    mu[cols] = S / n
    sd[cols] = np.sqrt(np.maximum(Q / n - (S / n) ** 2, 1e-12))
    if cache:
        np.savez(cache, mu=mu, sd=sd)
    return {"mu": mu, "sd": sd}


def our_samples():
    import c2s_process as c2sp
    import embed_c2s_batch as ecb

    return c2sp.list_unique_sample_paths(ecb.DEFAULT_CLASS1_DIR, ecb.DEFAULT_CLASS0_DIR)


def our_zstats(samples, feats):
    """Cohort mean / s.d. per marker over all our cells, as embed_c2s_batch's --marker-transform zpos."""
    from utils import deserialize

    S = Q = n = 0
    for _, p in samples:
        X = np.array([[d["biomarker_expression"][f] for f in feats] for _, d in deserialize(p).nodes(data=True)])
        S, Q, n = S + X.sum(0), Q + (X ** 2).sum(0), n + len(X)
    return S / n, np.sqrt(Q / n - (S / n) ** 2)


def our_sentences(samples, feats, zstats, seed=0):
    """Per sample: (sample id, node ids, prompts, spans, gene lists) for our cells, sentences as embed_c2s_batch
    (top features; zstats -> above-mean markers ranked by cohort z). Shared by `apply` and `train --data ours/mixed`."""
    import c2s_process as c2sp

    templates = json.load(open(PROMPTS))["model_input"]
    prng = random.Random(seed)
    for s_id, p in samples:
        adata = c2sp.build_c2s_anndata([(s_id, p)], "top", top_features=feats, zpos_stats=zstats)
        X, gn = np.asarray(adata.X), np.asarray(adata.var_names)
        prompts, spans, glists = [], [], []
        for r in range(X.shape[0]):
            nz = np.flatnonzero(X[r] > 0)
            genes = gn[nz[np.argsort(-X[r, nz], kind="stable")]].tolist()
            pr, sp = build_prompt(genes, prng.choice(templates))
            prompts.append(pr), spans.append(sp), glists.append(genes)
        yield s_id, adata.obs["node_id"].tolist(), prompts, spans, glists


def mixed_batches(atlas_make, ours_make, atlas_frac, counts):
    """Interleave two endless batch streams so atlas tokens make up ~atlas_frac of all tokens; each stream restarts
    (new seed) when exhausted, so every cell of the smaller-token dataset is reused across passes."""
    def endless(make, key):
        ep = 0
        while True:
            for b in make(ep):
                yield b
            ep += 1
            counts[key + "_passes"] = ep

    a_it, o_it = endless(atlas_make, "atlas"), endless(ours_make, "ours")
    while True:
        tot = counts["atlas"] + counts["ours"]
        use_atlas = atlas_frac >= 1 or (atlas_frac > 0 and counts["atlas"] <= atlas_frac * max(tot, 1))
        prompts, spans = next(a_it if use_atlas else o_it)
        counts["atlas" if use_atlas else "ours"] += sum(len(s_) for s_ in spans)
        yield prompts, spans


def sae_step(sae, opt, x, k, state, aux_k=512, aux_coef=1 / 32, dead_tokens=10_000_000):
    import torch

    pre = torch.relu((x - sae.b_d) @ sae.W_e.T + sae.b_e)
    top = torch.topk(pre, k, dim=1)
    z = torch.zeros_like(pre).scatter(1, top.indices, top.values)
    xhat = sae.decode(z)
    loss = ((xhat - x) ** 2).sum(1).mean()
    fired = (z > 0).any(0)
    state["since"] = torch.where(fired, torch.zeros_like(state["since"]), state["since"] + len(x))
    dead = state["since"] > dead_tokens
    if dead.any():
        pa = torch.topk(pre * dead, min(aux_k, int(dead.sum())), dim=1)
        e = (x - xhat).detach()
        za = torch.zeros_like(pre).scatter(1, pa.indices, pa.values)
        loss = loss + aux_coef * ((za @ sae.W_d.T - e) ** 2).sum(1).mean() / (e ** 2).sum(1).mean().clamp_min(1e-8)
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        sae.W_d.data /= sae.W_d.data.norm(dim=0, keepdim=True)
    return ((xhat - x) ** 2).sum().item(), dead.float().mean().item()


def train(args):
    """Train one TopK SAE per size in --latents-list (default: --latents) on the same activation stream.
    --data atlas: LuCA sentences (one pass, or --max-cells); ours: our cells' sentences; mixed: both, token-balanced
    by --atlas-token-frac, every cell of both datasets used and the smaller-token one reused across passes."""
    import torch

    dev = "cuda"
    acts = Activations(args.layer, dev, args.cache_dir)
    sizes = [int(x) for x in args.latents_list.split(",")] if args.latents_list else [args.latents]
    panel = args.panel_genes.split(",") if args.panel_genes else None
    az = atlas_zstats(args.h5ad, panel, os.path.join(os.path.dirname(args.h5ad), "luca_panel_zstats.npz")) \
        if args.atlas_zpos else None
    feats = args.top_features.split(",") if args.top_features else None
    counts = {"atlas": 0, "ours": 0, "atlas_passes": 0, "ours_passes": 0}

    def atlas_make(ep):
        return ((pr, sp) for pr, sp, _, _ in atlas_batches(args.h5ad, args.n_genes, args.batch, args.max_cells,
                                                          seed=ep, panel=panel, zstats=az))
    if args.data != "atlas":
        assert feats, "--top-features is required for --data ours/mixed"
        assert args.max_tokens < 10 ** 12, "set --max-tokens: ours/mixed streams cycle until it is reached"
        samples = our_samples()
        oz = our_zstats(samples, feats) if args.marker_transform == "zpos" else None

        def ours_make(ep):
            order = list(samples)
            random.Random(ep).shuffle(order)
            for _, _, prompts, spans, _ in our_sentences(order, feats, oz, seed=ep):
                for i in range(0, len(prompts), args.batch):
                    yield prompts[i:i + args.batch], spans[i:i + args.batch]
    if args.data == "atlas":
        stream = atlas_make(0)
    elif args.data == "ours":
        stream = mixed_batches(atlas_make, ours_make, 0.0, counts)
    else:
        stream = mixed_batches(atlas_make, ours_make, args.atlas_token_frac, counts)

    saes, buf, n_buf, scale = None, None, 0, None
    n_tok, step = 0, 0
    for prompts, spans in stream:
        a = torch.cat(acts(prompts, spans))
        if buf is None:  # first batch fixes the activation scale: mean squared norm = d
            scale = float((a.norm(dim=1) ** 2).mean().sqrt() / np.sqrt(a.shape[1]))
            buf = torch.empty(args.buffer, a.shape[1], device=dev, dtype=torch.float16)
            saes = []
            for m in sizes:
                sae = TopKSAE(a.shape[1], m, args.k)
                for p_ in sae.params:
                    p_.data = p_.data.to(dev)
                sae.b_d.data = (a / scale).mean(0)
                saes.append({"m": m, "sae": sae, "opt": torch.optim.Adam(sae.params, lr=args.lr),
                             "state": {"since": torch.zeros(m, device=dev)}, "err": 0.0, "dead": 0.0})
        a = (a / scale).half()
        take = min(len(a), args.buffer - n_buf)
        buf[n_buf:n_buf + take] = a[:take]
        n_buf += take
        if n_buf < args.buffer:
            continue
        perm = torch.randperm(args.buffer, device=dev)  # buffer full: train on its first half, refill that half
        half = perm[: args.buffer // 2]
        tot_var = 0.0
        for i in range(0, len(half), args.sae_batch):
            x = buf[half[i:i + args.sae_batch]].float()
            tot_var += ((x - x.mean(0)) ** 2).sum().item()
            for r in saes:
                err, r["dead"] = sae_step(r["sae"], r["opt"], x, args.k, r["state"])
                r["err"] += err
            step += 1
        n_tok += len(half)
        buf[: args.buffer // 2] = buf[perm[args.buffer // 2:]].clone()  # keep the unused half, refill the rest
        n_buf = args.buffer // 2
        mix = (f"  atlas/ours tokens {counts['atlas']:,}/{counts['ours']:,} passes {counts['atlas_passes']}/"
               f"{counts['ours_passes']}") if args.data != "atlas" else ""
        print(f"tokens {n_tok:,}  steps {step:,}  " + "  ".join(
            f"[{r['m']}] FVU {r['err'] / max(tot_var, 1e-9):.4f} dead {r['dead']:.2%}" for r in saes) + mix, flush=True)
        for r in saes:
            r["err"] = 0.0
        if n_tok >= args.max_tokens:
            break
    for r in saes:
        path = sae_path(args, r["m"])
        torch.save({"params": [t.detach().cpu() for t in r["sae"].params], "k": args.k, "layer": args.layer,
                    "scale": scale, "n_genes": args.n_genes, "tokens": n_tok, "panel": panel, "atlas_zstats": az,
                    "data": args.data, "our_features": feats, "our_transform": args.marker_transform,
                    "atlas_token_frac": args.atlas_token_frac, "token_counts": dict(counts)}, path)
        print(f"saved {path} after {n_tok:,} tokens")


def sae_path(args, latents=None):
    return os.path.join(OUT, f"pythia_token_sae_{latents or args.latents}{args.run}.pt")


def load_sae(args, dev):
    import torch

    ck = torch.load(sae_path(args), weights_only=False)
    sae = TopKSAE(*ck["params"][0].shape, ck["k"])
    for p_, v in zip(sae.params, ck["params"]):
        p_.data = v.to(dev)
    return sae, ck


def annotate(args):
    import pandas as pd
    import torch

    dev = "cuda"
    sae, ck = load_sae(args, dev)
    acts = Activations(ck["layer"], dev, args.cache_dir)
    m = sae.W_d.shape[1]
    fire_cells = {}  # cell type -> per-latent count of cells where the latent fires on any gene word
    n_cells = {}
    gene_id, pairs = {}, []  # (latent * n_vocab + gene id) for every firing, counted once at the end
    VOCAB = 1 << 20
    for prompts, spans, obs, genes in atlas_batches(args.h5ad, ck["n_genes"], args.batch, args.annot_cells, seed=1,
                                                    obs_cols=(args.cell_type_col,), panel=ck.get("panel"),
                                                    zstats=ck.get("atlas_zstats")):
        for a, ct, gl in zip(acts(prompts, spans), obs[args.cell_type_col].astype(str), genes):
            with torch.no_grad():
                on = sae.encode(a / ck["scale"]) > 0
            fire_cells.setdefault(ct, torch.zeros(m, device=dev))
            fire_cells[ct] += on.any(0).float()
            n_cells[ct] = n_cells.get(ct, 0) + 1
            gid = torch.tensor([gene_id.setdefault(g, len(gene_id)) for g in gl[: len(a)]], device=dev)
            t, j = torch.nonzero(on, as_tuple=True)
            pairs.append((j.long() * VOCAB + gid[t]).cpu().numpy())
    keys, counts = np.unique(np.concatenate(pairs), return_counts=True)
    genes_by_id = np.array(sorted(gene_id, key=gene_id.get))
    lat_of, gene_of = keys // VOCAB, keys % VOCAB
    order = np.lexsort((-counts, lat_of))  # by latent, most frequent gene first
    gene_counts = {}
    for l, g, c in zip(lat_of[order], gene_of[order], counts[order]):
        lst = gene_counts.setdefault(int(l), [])
        if len(lst) < 5:
            lst.append((genes_by_id[g], int(c)))
    cts = sorted(n_cells)
    F = torch.stack([fire_cells[c] / n_cells[c] for c in cts]).cpu().numpy()  # (cell types, latents)
    tot = sum(n_cells.values())
    overall = sum(fire_cells[c] for c in cts).cpu().numpy() / tot
    rows = []
    for j in range(m):
        enr = F[:, j] / max(overall[j], 1e-9)
        top_ct = np.argsort(-enr)[:3]
        g = gene_counts.get(j, [])
        rows.append({"latent": j, "frac_cells_firing": overall[j],
                     "top_cell_types": ";".join(f"{cts[i]}({enr[i]:.1f}x)" for i in top_ct if F[i, j] > 0),
                     "top_genes": ";".join(f"{gn}({c})" for gn, c in g)})
    pd.DataFrame(rows).to_csv(sae_path(args).replace(".pt", "_atlas_annot.csv"), index=False)
    print(f"annotated {tot:,} atlas cells; live latents {(overall > 0).sum()}/{m}")


def apply(args):
    import torch

    import c2s_process as c2sp

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sae, ck = load_sae(args, dev)
    acts = Activations(ck["layer"], dev, args.cache_dir)
    samples = our_samples()
    feats = args.top_features.split(",")
    marker_of = {g: f for f, g in c2sp.PROTEIN_TO_GENE.items() if g}
    zstats = our_zstats(samples, feats) if args.marker_transform == "zpos" else None
    # sparse rows: a dense cells x latents matrix would be ~90 GB at 32k latents; each cell has <= genes * k nonzeros
    cols, vals, arg, indptr, sid, node = [], [], [], [0], [], []
    for s_id, nodes, prompts, spans, glists in our_sentences(samples, feats, zstats, seed=0):
        for i in range(0, len(prompts), args.batch):
            for a, gl in zip(acts(prompts[i:i + args.batch], spans[i:i + args.batch]), glists[i:i + args.batch]):
                if len(gl):  # a cell with no expressed marker gets an empty row
                    with torch.no_grad():
                        z = sae.encode(a / ck["scale"])
                    mx, am = z.max(0)
                    j = torch.nonzero(mx > 0).squeeze(1)
                    cols.append(j.cpu().numpy().astype(np.int32))
                    vals.append(mx[j].half().cpu().numpy())
                    arg.append(np.array([feats.index(marker_of[g]) for g in gl], dtype=np.int8)[am[j].cpu().numpy()])
                indptr.append(indptr[-1] + (len(cols[-1]) if len(gl) else 0))
        sid += [s_id] * len(nodes)
        node += nodes
        print(f"  S{s_id}: {len(nodes)} cells", flush=True)
    assert len(indptr) == len(sid) + 1, "one sparse row per cell"
    out = sae_path(args).replace(".pt", f"_{args.tag}_cells.npz")
    # rows = cells; scipy.sparse.csr_matrix((max_act, col, indptr), shape=(len(node), n_latents)); same for argmax_marker
    np.savez_compressed(out, sample_id=np.array(sid), node=np.array(node), indptr=np.array(indptr, dtype=np.int64),
                        col=np.concatenate(cols), max_act=np.concatenate(vals), argmax_marker=np.concatenate(arg),
                        n_latents=sae.params[0].shape[1],
                        markers=np.array(feats))
    print(f"saved {out}")


def embed(args):
    """Cell embeddings for cell-level SAEs: mean of the residual stream after --layer blocks over the cell's gene words
    (each word's last token; --layer 12 = the last layer, as cell2sentence). Unlike cell2sentence's embed_cells_batched
    (mean over every position of the left-padded batch, padding and prompt template included), a cell's vector does not
    depend on its batch. --data atlas: LuCA panel sentences (our markers' genes; --marker-transform zpos -> atlas z,
    above-mean genes, as train --atlas-zpos); --data ours: our sentences as `apply`. --max-cells: smoke-test size."""
    import torch

    import c2s_process as c2sp

    dev = "cuda"
    acts = Activations(args.layer, dev, args.cache_dir)
    feats = args.top_features.split(",")
    # batch independence: a short prompt's vector must not change when a longer prompt shares its batch
    genes = [c2sp.PROTEIN_TO_GENE[f] for f in feats if c2sp.PROTEIN_TO_GENE.get(f)]
    tmpl = json.load(open(PROMPTS))["model_input"][0]
    (p1, s1), (p2, s2) = build_prompt(genes[:2], tmpl), build_prompt(genes, tmpl)
    v1, v2 = acts([p1], [s1])[0].mean(0), acts([p1, p2], [s1, s2])[0].mean(0)
    cos = float(torch.nn.functional.cosine_similarity(v1, v2, dim=0))
    assert cos > 0.999, f"embedding depends on batch composition (cos {cos:.4f})"
    print(f"batch-independence check OK (cos {cos:.5f})", flush=True)

    embs, meta = [], {}
    if args.data == "atlas":
        az = atlas_zstats(args.h5ad, genes, os.path.join(os.path.dirname(args.h5ad), "luca_panel_zstats.npz")) \
            if args.marker_transform == "zpos" else None
        rows, cts, nw = [], [], []
        for prompts, spans, obs, _ in atlas_batches(args.h5ad, args.n_genes, args.batch, args.max_cells, seed=0,
                                                    obs_cols=(args.cell_type_col,), panel=genes, zstats=az):
            embs += [a.mean(0).half().cpu().numpy() for a in acts(prompts, spans)]
            rows += obs.index.tolist()
            cts += obs[args.cell_type_col].astype(str).tolist()
            nw += [len(s) for s in spans]
            if len(rows) % 100_000 < args.batch:
                print(f"  {len(rows):,} atlas cells", flush=True)
        meta = {"row": np.array(rows), "cell_type": np.array(cts), "n_words": np.array(nw, dtype=np.int16)}
    else:
        samples = our_samples()
        zs = our_zstats(samples, feats) if args.marker_transform == "zpos" else None
        sid, node, nw = [], [], []
        for s_id, nodes, prompts, spans, glists in our_sentences(samples, feats, zs, seed=0):
            for i in range(0, len(prompts), args.batch):
                pr, sp = prompts[i:i + args.batch], spans[i:i + args.batch]
                ok = [j for j, s in enumerate(sp) if s]  # a cell with no expressed marker gets a NaN row
                vec = acts([pr[j] for j in ok], [sp[j] for j in ok]) if ok else []
                out = [np.full(acts.model.config.hidden_size, np.nan, dtype=np.float16)] * len(pr)
                for j, a in zip(ok, vec):
                    out[j] = a.mean(0).half().cpu().numpy()
                embs += out
            sid += [s_id] * len(nodes)
            node += nodes
            nw += [len(s) for s in spans]
            print(f"  S{s_id}: {len(nodes)} cells", flush=True)
            if args.max_cells and len(node) >= args.max_cells:
                break
        meta = {"sample_id": np.array(sid), "node": np.array(node), "n_words": np.array(nw, dtype=np.int16)}
    E = np.stack(embs)
    assert len(E) == len(meta["n_words"]), "one embedding per cell"
    out = os.path.join(args.emb_dir, f"pythia_cell_L{args.layer}_{args.data}_{args.tag}"
                                     f"{'_smoke' if args.max_cells else ''}.npz")
    np.savez(out, emb=E, layer=args.layer, features=np.array(feats), transform=args.marker_transform, **meta)
    print(f"saved {out}: {E.shape}, words/cell {np.mean(meta['n_words']):.2f}")


def _self_check():
    # mixed_batches: token shares follow atlas_frac, and a stream restarts (new pass) when exhausted
    counts = {"atlas": 0, "ours": 0, "atlas_passes": 0, "ours_passes": 0}
    a_make = lambda ep: iter([(["a"], [[(0, 1)] * 2])] * 3)  # 3 batches of 2 tokens per pass
    o_make = lambda ep: iter([(["o"], [[(0, 1)] * 5])] * 100)
    it = mixed_batches(a_make, o_make, 0.5, counts)
    for _ in range(40):
        next(it)
    assert abs(counts["atlas"] / (counts["atlas"] + counts["ours"]) - 0.5) < 0.1 and counts["atlas_passes"] >= 2
    p, s = build_prompt(["CDH1", "KRT8", "EGFR"], "Cell sentence: {cell_sentence}. n={num_genes} {organism}")
    assert [p[a:b] for a, b in s] == ["CDH1", "KRT8", "EGFR"]
    offsets = [(0, 4), (4, 5), (5, 14), (15, 17), (17, 19), (20, 24), (25, 29), (29, 30)]  # toy tokenization
    assert gene_token_index(offsets, s).tolist() == [4, 5, 6]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train", "annotate", "apply", "embed"])
    p.add_argument("--h5ad", default=os.path.join(os.environ.get("SCRATCH", ""), "luca", "luca_extended.h5ad"))
    p.add_argument("--latents", type=int, default=32768)
    p.add_argument("--run", default="", help="suffix for the checkpoint name, e.g. _300k for a --max-cells run")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--layer", type=int, default=6, help="residual stream after this many of the 12 blocks")
    p.add_argument("--n-genes", type=int, default=200)
    p.add_argument("--batch", type=int, default=32, help="cells per Pythia forward pass")
    p.add_argument("--buffer", type=int, default=2_000_000, help="activation buffer (gene words)")
    p.add_argument("--sae-batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-cells", type=int, default=None)
    p.add_argument("--panel-genes", default=None, help="comma-separated gene symbols: rank only these (panel-restricted)")
    p.add_argument("--max-tokens", type=int, default=10 ** 12)
    p.add_argument("--annot-cells", type=int, default=50_000)
    p.add_argument("--cell-type-col", default="cell_type")
    p.add_argument("--tag", default="nophospho")
    p.add_argument("--top-features", default=None)
    p.add_argument("--marker-transform", choices=["none", "zpos"], default="none")
    p.add_argument("--latents-list", default=None, help="train: comma-separated sizes trained on the same activations")
    p.add_argument("--data", choices=["atlas", "ours", "mixed"], default="atlas", help="train: sentence source")
    p.add_argument("--atlas-zpos", action="store_true", help="atlas panel sentences ranked by atlas z, above-mean only")
    p.add_argument("--atlas-token-frac", type=float, default=0.5, help="train --data mixed: share of atlas tokens")
    p.add_argument("--cache-dir", default=os.path.join(os.environ.get("SCRATCH", ""), "c2s_model_cache"))
    p.add_argument("--emb-dir", default="/oak/stanford/groups/paragm/gautam/c2s_embs", help="embed: output directory")
    args = p.parse_args()
    _self_check()
    {"train": train, "annotate": annotate, "apply": apply, "embed": embed}[args.cmd](args)


if __name__ == "__main__":
    main()
