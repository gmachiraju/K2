"""
GPU batch job: Cell2Sentence embeddings for every cell across the full 254-sample
cell-graph cohort (class1_dir 109 samples U class0_dir 254 samples, deduped -- see
c2s_process.list_unique_sample_paths). Attaches embeddings back onto per-sample
networkx graphs (new node attr "c2s_emb") and saves them to --graphs-out-dir.

Run on a GPU node via src/bash_scripts/embed_c2s.sbatch, not the login node.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

DEFAULT_CLASS1_DIR = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/prospected_final/k12r5fc_concept_overlay"
)
DEFAULT_CLASS0_DIR = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/for_ml/for_prospect_final"
)
DEFAULT_MODEL_CACHE_DIR = "/oak/stanford/groups/paragm/gautam/model_cache"
DEFAULT_GRAPHS_DIR = "/oak/stanford/groups/paragm/gautam/c2s_graphs"
DEFAULT_GRAPHS_DIR_TOP = "/oak/stanford/groups/paragm/gautam/c2s_graphs_topfeats"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--class1-dir", default=DEFAULT_CLASS1_DIR)
    p.add_argument("--class0-dir", default=DEFAULT_CLASS0_DIR)
    p.add_argument("--feature-filter", choices=["all", "top"], default="all")
    p.add_argument("--top-features", default=None,
                   help="comma-separated markers for --feature-filter top (overrides c2s_process.TOP_FEATURES)")
    p.add_argument("--feature-tag", default=None,
                   help="names this feature set in arrow cache files (required with --top-features)")
    p.add_argument(
        "--model-name-or-path",
        default="vandijklab/pythia-160m-c2s",
        help="768-dim checkpoint. Verified working with this cell2sentence version's "
        "CSModel/embed_cells on 2026-09-06: embeddings.shape == (n, 768). Note this is "
        "the original 2023/ICML2024 release (trained on immune tissue), not from the "
        "newer 'C2S-Pythia-*-cell-type-prediction' suite -- no 160m checkpoint exists "
        "in that suite (only 410m/1b, which are 1024/2048-dim).",
    )
    p.add_argument("--expect-embed-dim", type=int, default=768)
    p.add_argument("--model-cache-dir", default=DEFAULT_MODEL_CACHE_DIR)
    p.add_argument("--arrow-cache-dir", default=None, help="default: $SCRATCH/c2s_cache")
    p.add_argument("--graphs-out-dir", default=None, help="default depends on --feature-filter")
    p.add_argument("--attr-name", default="c2s_emb", help="node attr the embeddings are written to")
    p.add_argument(
        "--slim",
        action="store_true",
        help="write node-only graphs (same node order, just --attr-name as float16) instead of a "
        "full copy of each source graph -- ~6GB vs ~9GB+ per model; run_verifier_suite.py reads "
        "concept/salient from the base graphs and only needs these for the embeddings",
    )
    p.add_argument("--marker-transform", choices=["none", "zpos"], default="none",
                   help="zpos: z-score markers against cohort stats, keep above-mean markers (c2s_process.zpos_transform)")
    p.add_argument("--inference-batch-size", type=int, default=32)
    p.add_argument("--sample-limit", type=int, default=None)
    p.add_argument("--cell-limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        if args.sample_limit is None:
            args.sample_limit = 2
        if args.cell_limit is None:
            args.cell_limit = 20

    if args.top_features is not None:
        args.top_features = [f.strip() for f in args.top_features.split(",") if f.strip()]
        if args.feature_filter != "top" or not args.feature_tag:
            p.error("--top-features needs --feature-filter top and a --feature-tag")
    if args.arrow_cache_dir is None:
        args.arrow_cache_dir = os.path.join(os.environ["SCRATCH"], "c2s_cache")

    if args.graphs_out_dir is None:
        args.graphs_out_dir = DEFAULT_GRAPHS_DIR_TOP if args.feature_filter == "top" else DEFAULT_GRAPHS_DIR
        if args.smoke_test:
            args.graphs_out_dir = args.graphs_out_dir.rstrip("/") + "_smoketest"

    return args


def main():
    args = parse_args()

    # Must be set before importing anything HF-related (via c2s_process -> cell2sentence).
    os.makedirs(args.model_cache_dir, exist_ok=True)
    os.environ["HF_HOME"] = os.path.join(args.model_cache_dir, "hf_home")
    os.environ["XDG_CACHE_HOME"] = os.path.join(args.model_cache_dir, "xdg_cache")
    os.environ["PIP_CACHE_DIR"] = os.path.join(args.model_cache_dir, "pip_cache")

    import networkx as nx
    import numpy as np
    from tqdm import tqdm

    import c2s_process as c2sp
    from utils import deserialize, serialize

    os.makedirs(args.arrow_cache_dir, exist_ok=True)
    os.makedirs(args.graphs_out_dir, exist_ok=True)

    samples = c2sp.list_unique_sample_paths(args.class1_dir, args.class0_dir)
    if args.sample_limit is not None:
        samples = samples[: args.sample_limit]
    print(f"resolved {len(samples)} unique samples")

    # Pre-flight schema check: verify every sample's biomarker_expression keys match
    # the first sample's, across BOTH source directories, before spending GPU time.
    print("pre-flight schema check...")
    reference_keys = None
    reference_sample_id = None
    mismatched = []
    acc = None  # cohort sums for --marker-transform zpos
    for sample_id, path in tqdm(samples):
        G = deserialize(path)
        keys = list(next(iter(G.nodes(data=True)))[1]["biomarker_expression"].keys())
        if reference_keys is None:
            reference_keys, reference_sample_id = keys, sample_id
        elif keys != reference_keys:
            mismatched.append(sample_id)
        if args.marker_transform == "zpos":
            feats = c2sp.select_features(keys, args.feature_filter, args.top_features)
            X = np.array([[d["biomarker_expression"][f] for f in feats] for _, d in G.nodes(data=True)], dtype=float)
            acc = (X.sum(0), (X ** 2).sum(0), len(X)) if acc is None else (acc[0] + X.sum(0), acc[1] + (X ** 2).sum(0), acc[2] + len(X))
    if mismatched:
        raise ValueError(
            f"biomarker_expression keys for samples {mismatched} don't match "
            f"sample {reference_sample_id}'s keys/order ({reference_keys})"
        )
    print("pre-flight schema check passed")
    zpos_stats = None
    if args.marker_transform == "zpos":
        mean = acc[0] / acc[2]
        zpos_stats = (mean, np.sqrt(acc[1] / acc[2] - mean ** 2))
        print(f"zpos cohort stats over {acc[2]} cells: mean {np.round(mean, 2)}, std {np.round(zpos_stats[1], 2)}")
    n_fallback = 0

    csmodel = None
    n_done, n_skipped = 0, 0
    embedded_node_ids_by_sample = {}  # only populated for samples embedded this run
    for sample_id, path in tqdm(samples):
        out_path = os.path.join(args.graphs_out_dir, os.path.basename(path))
        if os.path.exists(out_path) and not args.overwrite:
            n_skipped += 1
            continue

        adata = c2sp.build_c2s_anndata(
            [(sample_id, path)], args.feature_filter, top_features=args.top_features, cell_limit=args.cell_limit,
            zpos_stats=zpos_stats,
        )
        n_fallback += adata.uns["n_fallback"]
        embeddings, _, csmodel = c2sp.embed_corpus(
            adata,
            model_name_or_path=args.model_name_or_path,
            arrow_cache_dir=args.arrow_cache_dir,
            model_cache_dir=args.model_cache_dir,
            arrow_save_name=f"c2s_{args.feature_tag or args.feature_filter}_S{sample_id}",
            inference_batch_size=args.inference_batch_size,
            csmodel=csmodel,
        )
        if embeddings.shape[1] != args.expect_embed_dim:
            raise ValueError(
                f"embedding dim {embeddings.shape[1]} != --expect-embed-dim "
                f"{args.expect_embed_dim} -- wrong model checkpoint?"
            )

        node_ids = adata.obs["node_id"].to_numpy()
        emb_by_node = {int(n): embeddings[i] for i, n in enumerate(node_ids)}
        if args.slim:
            G = nx.Graph()
            G.add_nodes_from((n, {args.attr_name: e.astype(np.float16)}) for n, e in emb_by_node.items())
        else:
            G = deserialize(path).copy()
            nx.set_node_attributes(G, emb_by_node, args.attr_name)
        serialize(G, out_path)
        embedded_node_ids_by_sample[sample_id] = set(emb_by_node.keys())
        n_done += 1

    print(f"done: {n_done} embedded, {n_skipped} skipped (already present); "
          f"cells with no above-mean marker (kept top marker): {n_fallback}")

    if args.smoke_test:
        print("smoke-test checks...")
        for sample_id, path in samples:
            if sample_id not in embedded_node_ids_by_sample:
                continue  # skipped this run (already existed from a prior run)
            out_path = os.path.join(args.graphs_out_dir, os.path.basename(path))
            G = deserialize(out_path)
            for node in embedded_node_ids_by_sample[sample_id]:
                data = G.nodes[node]
                assert args.attr_name in data, f"missing {args.attr_name} on sample {sample_id} node {node}"
                assert len(data[args.attr_name]) == args.expect_embed_dim
        resolved = dict(c2sp.list_unique_sample_paths(args.class1_dir, args.class0_dir))
        assert os.path.normpath(os.path.dirname(resolved[104])) == os.path.normpath(args.class1_dir), (
            "sample 104 (known to exist in both dirs) should resolve to class1_dir"
        )
        print("smoke-test checks passed")


if __name__ == "__main__":
    main()
