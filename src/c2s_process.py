"""
Cell2Sentence backend for Step10B-TranscriptEmbeds.ipynb: protein->gene mapping,
cell/feature filtering over cell graphs, AnnData construction, embedding via the
cell2sentence package, and pooling cell embeddings into patient/graph-level vectors.
"""
import glob
import math
import os
import re

import anndata as ad
import numpy as np
import pandas as pd

from utils import deserialize

# --- protein -> gene symbol mapping -------------------------------------------
# Hand-curated for this CellDIVE lung panel. Phosphosite antibodies map to their
# parent gene. Where a phosphosite and its total-protein antibody are both in the
# panel (EGFR, ERK, STAT3), the phosphosite token is suffixed to avoid colliding
# with the parent gene symbol -- cell2sentence indexes genes positionally by
# adata.var_names, so duplicate var_names would silently corrupt that mapping.
# PHOSPHOTYROSINE and PANKERATIN/ERK are pan/multi-target antibodies without a
# clean 1:1 gene; sanity-check these against your own conventions.
PROTEIN_TO_GENE = {
    "AKT": "AKT1",
    "AMPHIREGULIN": "AREG",
    "BETA_CATENIN": "CTNNB1",
    "BETA_TUBULIN": "TUBB",
    "CA9": "CA9",
    "CK5": "KRT5",
    "CK7": "KRT7",
    "CMET": "MET",
    "CYCLIN_B": "CCNB1",
    "ECAD": "CDH1",
    "EGFR": "EGFR",
    "EGFR_PY1068": "EGFR_pY1068",
    "ERK": "MAPK1",  # pan-ERK antibody; MAPK1 (ERK2) used by convention, ambiguous with MAPK3 (ERK1)
    "ERK1_2_PT202_PY204": "MAPK1_pT202pY204",
    "HER2": "ERBB2",
    "IGF1R": "IGF1R",
    "NAKATPASE": "ATP1A1",
    "P21": "CDKN1A",
    "P4EBP1": "EIF4EBP1",
    "PANKERATIN": "KRT8",  # pan-cytokeratin antibody; no single gene, KRT8 used by convention
    "PGSK3BETA": "GSK3B",
    "PHISTONEH3": "H3-3A",
    "PHOSPHOTYROSINE": None,  # pan-phosphotyrosine antibody, not gene-specific -- excluded
    "PTEN": "PTEN",
    "RRM1": "RRM1",
    "S6": "RPS6",
    "STAT3": "STAT3",
    "STAT3_PY705": "STAT3_pY705",
    "VGFR2": "KDR",
}

MORPHOLOGY_FEATURES = ["AREA_CELL", "ECCENTRICITY", "MAJORAXISLENGTH", "MINORAXISLENGTH", "PERIMETER"]

# Graph nodes' numeric 'cell_type' attribute -> label. Determined empirically: code 1.0
# has much higher mean CK7/PANKERATIN (epithelial cytokeratin markers) than code 2.0
# (e.g. in S104: CK7 5.69 vs 3.89, PANKERATIN 9.49 vs 6.55) -- not from any existing
# label file. Only used for C2S's templated response text, never read by embed_cells.
CELL_TYPE_LABELS = {1.0: "epithelial NSCLC cell", 2.0: "non-epithelial NSCLC cell"}

# TODO(gautam): fill in once the "most important features" subset is finalized.
# select_features(mode="top") raises until this is populated.
TOP_FEATURES = []


def validate_gene_map():
    """Sanity check: every protein marker has an entry, and mapped gene symbols are unique."""
    genes = [g for g in PROTEIN_TO_GENE.values() if g]
    dupes = sorted({g for g in genes if genes.count(g) > 1})
    if dupes:
        raise ValueError(f"duplicate gene symbols in PROTEIN_TO_GENE: {dupes}")
    return True


def select_features(feature_names, mode, top_features=None):
    """mode='all' -> every protein marker with a gene mapping; mode='top' -> TOP_FEATURES."""
    if mode == "all":
        return [f for f in feature_names if PROTEIN_TO_GENE.get(f)]
    elif mode == "top":
        top_features = TOP_FEATURES if top_features is None else top_features
        if not top_features:
            raise ValueError(
                "mode='top' requires TOP_FEATURES to be populated in c2s_process.py "
                "(currently empty -- the 'most important features' subset is still TBD)."
            )
        missing = [f for f in top_features if f not in feature_names]
        if missing:
            raise ValueError(f"top_features not found among available markers: {missing}")
        return top_features
    raise ValueError(f"mode must be 'all' or 'top', got {mode!r}")


def rank_order_sentence(expr_vec, feature_names, gene_map=PROTEIN_TO_GENE):
    """
    Rank-order a single cell's expression vector by descending value and map
    surviving features to gene symbols. Mirrors cell2sentence's own rank
    transformation (cell2sentence.utils.generate_sentences); kept here as a
    standalone, library-independent utility for inspecting/sanity-checking cell
    sentences without going through CSData/AnnData.
    """
    pairs = [
        (feature_names[i], expr_vec[i])
        for i in range(len(feature_names))
        if gene_map.get(feature_names[i])
    ]
    pairs.sort(key=lambda p: p[1], reverse=True)
    return [gene_map[f] for f, _ in pairs]


def get_salient_mask(G):
    """
    {node: bool}, True iff the node's 'salient' attribute is a non-NaN value
    (an int subgroup id). NOTE: this differs from Step10-FeatureOnly.ipynb's
    `if sal_mask[k]` pattern, which filters on truthiness and would incorrectly
    drop salient subgroup 0 (falsy in Python).
    """
    mask = {}
    for node, data in G.nodes(data=True):
        val = data.get("salient")
        mask[node] = val is not None and not (isinstance(val, float) and math.isnan(val))
    return mask


def _sample_id_from_path(path):
    m = re.match(r"S(\d+)", os.path.basename(path))
    if not m:
        raise ValueError(f"could not parse sample id from filename: {path}")
    return int(m.group(1))


def list_unique_sample_paths(class1_dir, class0_dir):
    """
    One (sample_id, path) per unique sample id across both directories, preferring
    class1_dir when an id exists in both -- class1_dir's copy is a strict superset
    (same cells, plus concept/salient node attrs). Dedup is keyed on the
    regex-parsed integer id (_sample_id_from_path), not the filename, since the two
    directories use different naming conventions for the same sample
    (e.g. S104_joint_concept.obj vs S104.obj).
    """
    resolved = {}
    for d in (class0_dir, class1_dir):  # class1_dir second -> wins on collision
        for path in glob.glob(os.path.join(d, "*.obj")):
            resolved[_sample_id_from_path(path)] = path
    return sorted(resolved.items())


def zpos_transform(X, mean, std):
    """
    Expression-style ranking for protein panels: z-score each marker against cohort stats, keep only
    above-mean markers (cell2sentence drops zeros, so a cell's sentence lists the markers it over-expresses,
    ranked). A cell with no above-mean marker keeps its single highest-z marker so no sentence is empty.
    Returns (X_out, n_fallback_cells).
    """
    Z = (X - mean) / std
    out = np.where(Z > 0, Z, 0.0)
    empty = ~(out > 0).any(1)
    out[empty, Z[empty].argmax(1)] = 1e-6
    return out, int(empty.sum())


def build_c2s_anndata(graph_dir_or_paths, feature_filter, top_features=None, sample_limit=None, cell_limit=None,
                      zpos_stats=None):
    """
    Build one AnnData across every cell in the given cell graphs, ready to
    hand to cell2sentence.CSData.adata_to_arrow (which performs the actual rank
    transform into cell sentences). Cell-level salient/non-salient filtering is
    deferred to pool_sample_embeddings, so a single embedding pass here can
    serve both the "all cells" and "salient cells" configs for a given feature
    set -- no need to embed the same feature set twice.

    graph_dir_or_paths: either a directory (glob every *.obj file in it, sample id
        parsed from each filename) or an explicit [(sample_id, path), ...] list
        (e.g. from list_unique_sample_paths, for pulling samples from more than
        one directory).
    feature_filter: "all" (protein markers with a gene mapping) or "top" (TOP_FEATURES)
    sample_limit: cap the number of sample-graph files, for prototyping.
    zpos_stats: optional (mean, std) per selected marker over the cohort -> zpos_transform.
    cell_limit: cap the total number of cells collected (each sample graph has
        thousands of cells, so even sample_limit=1-2 is too many cells for a quick
        CPU smoke test of the embedding step -- use this to cap that directly).
    """
    if isinstance(graph_dir_or_paths, str):
        paths = sorted(glob.glob(os.path.join(graph_dir_or_paths, "*.obj")))
        sample_id_paths = [(_sample_id_from_path(p), p) for p in paths]
    else:
        sample_id_paths = list(graph_dir_or_paths)
    if sample_limit is not None:
        sample_id_paths = sample_id_paths[:sample_limit]
    if not sample_id_paths:
        raise ValueError(f"no sample graphs found: {graph_dir_or_paths!r}")

    rows, sample_ids, node_ids, is_salient_col, cell_type_col = [], [], [], [], []
    feature_names, gene_names = None, None

    for sample_id, path in sample_id_paths:
        G = deserialize(path)
        salient_mask = get_salient_mask(G)

        for node, data in G.nodes(data=True):
            if cell_limit is not None and len(rows) >= cell_limit:
                break
            expr = data["biomarker_expression"]
            if feature_names is None:
                feature_names = select_features(list(expr.keys()), feature_filter, top_features)
                gene_names = [PROTEIN_TO_GENE[f] for f in feature_names]

            rows.append([expr[f] for f in feature_names])
            sample_ids.append(sample_id)
            node_ids.append(node)
            is_salient_col.append(salient_mask[node])
            cell_type_col.append(CELL_TYPE_LABELS[data["cell_type"]])

        if cell_limit is not None and len(rows) >= cell_limit:
            break

    X = np.array(rows, dtype=float)
    n_fallback = 0
    if zpos_stats is not None:
        X, n_fallback = zpos_transform(X, *zpos_stats)
    obs = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "node_id": node_ids,
            "is_salient": is_salient_col,
            "cell_type": cell_type_col,
            # C2S's cell_type_prediction prompt template requires an "organism" field
            # to fill in ("...a {organism} cell..."); constant since this is all human tissue.
            "organism": "human",
        },
        index=[f"S{s}_{n}" for s, n in zip(sample_ids, node_ids)],
    )
    adata = ad.AnnData(X=X, obs=obs)
    adata.uns["n_fallback"] = n_fallback
    adata.var_names = gene_names
    return adata


def embed_corpus(
    adata,
    model_name_or_path,
    arrow_cache_dir,
    model_cache_dir,
    arrow_save_name,
    model_save_name=None,
    n_genes=None,
    inference_batch_size=8,
    random_state=42,
    csmodel=None,
):
    """
    Runs the actual cell2sentence pipeline: adata -> rank-ordered cell sentences
    (via CSData.adata_to_arrow) -> per-cell embeddings (via CSModel + embed_cells).

    arrow_cache_dir: ephemeral, per-call arrow dataset cache -- point at $SCRATCH.
    model_cache_dir: downloaded/re-saved model weights, reused across calls -- point
        at persistent storage (e.g. OAK) so repeat runs don't re-download. Note:
        CSModel/embed_cells load the model via an explicit cache_dir under this
        directory, bypassing HF_HOME entirely (see cell2sentence/csmodel.py) --
        this param, not an env var, is what makes weights persist.
    arrow_save_name: unique per call (e.g. per sample id) to avoid arrow-dataset
        collisions between calls.
    model_save_name: stable across calls for a given model_name_or_path (defaults
        to model_name_or_path with "/" replaced by "__") so repeat runs hit the
        cache instead of re-downloading.
    csmodel: an already-built CSModel to reuse instead of rebuilding -- pass this
        when looping over many samples with the same model, and thread the
        returned csmodel back in on the next call.

    Returns (embeddings, csdata, csmodel).
    """
    import cell2sentence as cs
    from cell2sentence.tasks import embed_cells

    if n_genes is None:
        n_genes = adata.shape[1]  # our panels are tiny (<=29 genes); no truncation needed
    if model_save_name is None:
        model_save_name = model_name_or_path.replace("/", "__")

    arrow_ds, vocabulary = cs.CSData.adata_to_arrow(
        adata=adata,
        random_state=random_state,
        sentence_delimiter=" ",
        label_col_names=["sample_id", "node_id", "is_salient", "organism", "cell_type"],
    )
    csdata = cs.CSData.csdata_from_arrow(
        arrow_dataset=arrow_ds,
        vocabulary=vocabulary,
        save_dir=arrow_cache_dir,
        save_name=arrow_save_name,
        dataset_backend="arrow",
    )
    if csmodel is None:
        csmodel = cs.CSModel(
            model_name_or_path=model_name_or_path,
            save_dir=model_cache_dir,
            save_name=model_save_name,
        )
    import torch

    # embed_cells reloads the model with transformers' default dtype ("auto" in v5 -> bf16 for
    # C2S-Scale-Gemma), and embed_cells_batched's .numpy() can't take bf16. Cast to fp32 first,
    # matching the fp32 Pythia checkpoints. .float() is in-place, so a no-op after the 1st batch.
    if "embed_cells_batched" not in vars(csmodel):
        batched = csmodel.embed_cells_batched
        csmodel.embed_cells_batched = lambda model, *a, **kw: batched(model.float(), *a, **kw)

    # cell2sentence's embed_cells_batched runs the forward pass without no_grad, so autograd
    # holds every layer's activations -- OOMs a 1B model on a 12GB GPU. Same outputs, no graph.
    with torch.inference_mode():
        embeddings = embed_cells(
            csdata=csdata,
            csmodel=csmodel,
            n_genes=n_genes,
            inference_batch_size=inference_batch_size,
        )
    return embeddings, csdata, csmodel


def salient_hybrid_keep_mask(sample_id, is_salient):
    """
    Per-sample cell selection: salient cells if that sample has any, else all of
    its cells -- class0-only samples never carry salient info, so "salient" alone
    would drop them entirely rather than falling back to "all cells for class-0".
    Shared by pool_sample_embeddings's "salient_hybrid" cell_filter and
    verifier_features.compute_patient_concept_features.
    """
    sample_id = np.asarray(sample_id)
    is_salient = np.asarray(is_salient)
    keep = np.zeros(len(sample_id), dtype=bool)
    for s in np.unique(sample_id):
        rows = sample_id == s
        sample_salient = is_salient[rows]
        keep[rows] = sample_salient if sample_salient.any() else True
    return keep


def pool_sample_embeddings(embeddings, obs, cell_filter="all", pooling="mean"):
    """
    Gathers per-cell embeddings by sample_id and pools within each sample into
    one embedding per patient/graph -- mirrors Step10's get_clf_dataset(_hybrid)
    pooling pattern, applied to C2S embeddings instead of raw expression vectors.

    embeddings: (n_cells, embed_dim) array, row-aligned with `obs`
    obs: DataFrame (or adata.obs) with 'sample_id' and 'is_salient' columns
    cell_filter: "all" pools every cell in the sample; "salient" restricts to
        is_salient cells (drops samples with zero salient cells entirely);
        "salient_hybrid" restricts to is_salient cells but falls back to all
        cells for samples with zero salient cells instead of dropping them
    pooling: "mean" or "max"

    Returns (sample_ids, pooled) where pooled is (n_samples, embed_dim), sorted
    by sample_id.
    """
    sample_id = np.asarray(obs["sample_id"])
    is_salient = np.asarray(obs["is_salient"])

    if cell_filter == "salient":
        keep = is_salient
        embeddings, sample_id = embeddings[keep], sample_id[keep]
    elif cell_filter == "salient_hybrid":
        keep = salient_hybrid_keep_mask(sample_id, is_salient)
        embeddings, sample_id = embeddings[keep], sample_id[keep]
    elif cell_filter != "all":
        raise ValueError(
            f"cell_filter must be 'all', 'salient', or 'salient_hybrid', got {cell_filter!r}"
        )

    if pooling not in ("mean", "max"):
        raise ValueError(f"pooling must be 'mean' or 'max', got {pooling!r}")
    pool_func = np.mean if pooling == "mean" else np.max

    unique_samples = sorted(set(sample_id.tolist()))
    pooled = np.stack([pool_func(embeddings[sample_id == s], axis=0) for s in unique_samples])
    return unique_samples, pooled


def run_cv_eval(X, y, model_zoo, cv=5):
    """
    Cross-validated AUROC/AUPRC across an arbitrary {name: estimator} zoo. Lifted
    from Step10B-TranscriptEmbeds.ipynb's original inline run_cv_eval, parameterized
    by model_zoo so callers (the notebook's MODEL_ZOO, train_verifiers.py's
    VERIFIER_ZOO) don't each need their own copy of the CV loop.
    """
    from sklearn.model_selection import StratifiedKFold, cross_validate

    y = np.asarray(y)
    class_counts = np.bincount(y)
    if len(class_counts) < 2 or class_counts.min() == 0:
        print(f"skipping CV eval: need at least 2 classes with samples (got counts {class_counts.tolist()}, n={len(y)})")
        return None
    n_splits = min(cv, class_counts.min())
    if n_splits < 2:
        print(f"skipping CV eval: not enough samples per class for cross-validation (n={len(y)})")
        return None
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []
    for name, clf in model_zoo.items():
        scores = cross_validate(clf, X, y, cv=skf, scoring=["roc_auc", "average_precision"])
        rows.append(
            {
                "model": name,
                "auroc_mean": scores["test_roc_auc"].mean(),
                "auroc_std": scores["test_roc_auc"].std(),
                "auprc_mean": scores["test_average_precision"].mean(),
                "auprc_std": scores["test_average_precision"].std(),
            }
        )
    return pd.DataFrame(rows)
