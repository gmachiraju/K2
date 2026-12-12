"""
Patient-level binary classification "verifiers" over pooled Cell2Sentence embeddings.
Reads per-sample cell graphs (with a "c2s_emb" node attribute, written by
embed_c2s_batch.py) directly -- no separate flat embeddings file is kept, to avoid
duplicating several GB of embedding data on OAK.

VERIFIER_ZOO starts with a single model (elasticnet logistic regression, matching
Step9-KnowledgeDistill.ipynb's existing hyperparams) but is structured as a dict so
more verifiers can be added later.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

DEFAULT_LABEL_DICT = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/processed/label_dict.obj"
)
DEFAULT_GRAPHS_DIR = "/oak/stanford/groups/paragm/gautam/c2s_graphs"
DEFAULT_GRAPHS_DIR_TOP = "/oak/stanford/groups/paragm/gautam/c2s_graphs_topfeats"
DEFAULT_OUTPUTS_DIR = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--feature-filter", choices=["all", "top"], default="all")
    p.add_argument("--graphs-dir", default=None, help="default depends on --feature-filter")
    p.add_argument("--label-dict", default=DEFAULT_LABEL_DICT)
    p.add_argument("--cell-filter", choices=["all", "salient"], default="all")
    p.add_argument("--pooling", choices=["mean", "max"], default="mean")
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--output", default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.graphs_dir is None:
        args.graphs_dir = DEFAULT_GRAPHS_DIR_TOP if args.feature_filter == "top" else DEFAULT_GRAPHS_DIR
        if args.smoke_test:
            args.graphs_dir = args.graphs_dir.rstrip("/") + "_smoketest"

    if args.output is None:
        args.output = os.path.join(
            DEFAULT_OUTPUTS_DIR,
            f"verifier_cv_results_{args.feature_filter}-feats_{args.cell_filter}-cells.obj",
        )

    return args


def load_embeddings(graphs_dir):
    """Reads c2s_emb node attrs straight out of the per-sample graphs. Thin wrapper
    around verifier_features.load_node_attr, kept for backward compatibility."""
    from verifier_features import load_node_attr

    return load_node_attr(graphs_dir, "c2s_emb")


def main():
    args = parse_args()

    import c2s_process as c2sp
    from utils import deserialize, serialize

    VERIFIER_ZOO = build_verifier_zoo()

    print(f"loading embeddings from {args.graphs_dir}")
    embeddings, obs = load_embeddings(args.graphs_dir)
    print(f"{embeddings.shape[0]} cells across {obs['sample_id'].nunique()} samples")

    sample_ids, pooled = c2sp.pool_sample_embeddings(
        embeddings, obs, cell_filter=args.cell_filter, pooling=args.pooling
    )
    print(f"pooled to {pooled.shape} (cell_filter={args.cell_filter!r})")
    if args.cell_filter == "salient":
        print(f"note: {len(sample_ids)} samples survive salient filtering (samples with no "
              f"salient info drop out entirely)")

    label_dict = deserialize(args.label_dict)
    keep = [sid in label_dict for sid in sample_ids]
    missing = [sid for sid, k in zip(sample_ids, keep) if not k]
    if missing:
        print(f"warning: dropping {len(missing)} samples missing from label_dict: {missing}")
    sample_ids = [sid for sid, k in zip(sample_ids, keep) if k]
    pooled = pooled[keep]
    y = [label_dict[sid] for sid in sample_ids]

    results = c2sp.run_cv_eval(pooled, y, VERIFIER_ZOO, cv=args.cv)
    print(results)
    if results is not None:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        serialize(results, args.output)
        print(f"saved results to {args.output}")


def build_verifier_zoo():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler

    return {
        "elasticnet": Pipeline(
            [
                ("scaler", MinMaxScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        l1_ratio=0.5,
                        random_state=6,
                        max_iter=10000,
                        tol=1e-6,
                    ),
                ),
            ]
        ),
    }


if __name__ == "__main__":
    main()
