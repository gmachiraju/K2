"""
Runs the 14 buildable feature/pooling arms from docs/Verifiers.md through the same
elasticnet, 5-fold CV verifier, for raw (34d), the encoder emb (512d), and one or more
Cell2Sentence models (--c2s-source, repeatable). Reports one results table plus a
paired-dot chart per metric (AUROC, AUPRC).

Saliency arms (cell_filter="salient_hybrid") run under several `is_salient` variants,
because the original labels are label-dependent: every sample carrying them (n=109) is
class 1, every sample without them (n=145) is class 0, so each held-out sample's input is
built using its own label:

  label        -- the original labels (salient cells for class 1, all cells for class 0)
  labelfree    -- the same rule that produced them (K2Model.prospect -> per-graph min-max
                  -> Otsu, test_signal.get_binary_P) applied to all 254 samples
  null-random  -- class-1 only, like `label`: random cells, same count as that sample's
                  salient cells; class 0 keeps all cells. --n-seeds runs
  null-area    -- class-1 only: the largest cells by AREA_CELL, same count
  null-concept -- class-1 only: random cells with the same per-concept counts as that
                  sample's salient set, so only the within-concept choice differs from
                  `label`. --n-seeds runs

Caveat: labelfree removes the test-time label use, but the prospector kernel (and the
sprite weights derived from it) were still fit on all samples' labels, not per CV fold.
Non-saliency arms use no labels, so they run once (variant "none").
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

DEFAULT_LABEL_DICT = (
    "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
    "/processed/label_dict.obj"
)
DEFAULT_GRAPHS_DIR = "/oak/stanford/groups/paragm/gautam/c2s_graphs"
DEFAULT_K2MODEL_PATH = (
    "/oak/stanford/groups/paragm/hazy_backup/code/gmachi/prospection/K2/notebooks"
    "/spatial-bio/outputs/gridsearch_results_final/k2models"
    "/k12_r5_alpha10000000000.0000_tau1.00_lamnan.model"
)
DEFAULT_OUTPUTS_DIR = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
# name=graphs_dir:node_attr. vandijklab/pythia-160m-c2s, written by embed_c2s_batch.py.
DEFAULT_C2S_SOURCES = [f"pythia-160m={DEFAULT_GRAPHS_DIR}:c2s_emb"]

# (arm, feature, cell_filter, centroid_scope, use_sprite_weights); centroid_scope None = mean-pool.
# feature "c2s" expands to one source per --c2s-source.
ARMS = [
    ("vanilla-raw34d", "raw", "all", None, False),
    ("vanilla-emb512d", "emb", "all", None, False),
    ("vanilla-c2s", "c2s", "all", None, False),
    ("saliency-raw34d", "raw", "salient_hybrid", None, False),
    ("saliency-emb512d", "emb", "salient_hybrid", None, False),
    ("saliency-c2s", "c2s", "salient_hybrid", None, False),
    ("spatial-raw34d-patient", "raw", "all", "per_patient", False),  # == vanilla-raw34d, see docs
    ("spatial-c2s-patient", "c2s", "all", "per_patient", False),  # == vanilla-c2s, see docs
    ("spatial-raw34d-global", "raw", "all", "global", False),
    ("spatial-c2s-global", "c2s", "all", "global", False),
    ("spatial-saliency-raw34d-patient", "raw", "salient_hybrid", "per_patient", True),
    ("spatial-saliency-c2s-patient", "c2s", "salient_hybrid", "per_patient", True),
    ("spatial-saliency-raw34d-global", "raw", "salient_hybrid", "global", True),
    ("spatial-saliency-c2s-global", "c2s", "salient_hybrid", "global", True),
]

FEATURE_NAMES = {"raw": "Raw 34d", "emb": "Encoder 512d", "c2s": "C2S"}


def arm_label(arm):
    """Chart label spelled out from the arm's settings, e.g. 'Raw 34d: cohort concept centroids, all cells'."""
    _, feature, cell_filter, scope, use_sprite = next(a for a in ARMS if a[0] == arm)
    if scope is None:
        pool = "mean"
    else:
        pool = f"{'kernel-weighted ' if use_sprite else ''}{'cohort' if scope == 'global' else 'own'} concept centroids"
        pool += "" if use_sprite or scope == "global" else " (= mean)"  # identity, see docs
    cells = "salient cells" if cell_filter == "salient_hybrid" else "all cells"
    return f"{FEATURE_NAMES[feature]}: {pool}, {cells}"


# Categorical slots 1, 2, 3, 7, 5 (validated together, light mode); fixed per source, in order.
SOURCE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e87ba4"]  # unused by the paper charts (2026-12-10)
# Paper charts are grayscale and marker-driven (group colors are reserved for cell groups): source = marker shape.
SOURCE_MARKERS = {"raw34d": "o", "emb512d": "s", "c2s:pythia-160m": "^", "c2s:c2s-scale-1b": "v",
                  "c2s:c2s-gemma-2b": "p"}


def source_markers(sources):
    """Marker per source: SOURCE_MARKERS, then unused shapes (never the null marks x + D)."""
    spare = [m for m in "o s ^ v p h < >".split() if m not in SOURCE_MARKERS.values()]
    return {s: SOURCE_MARKERS.get(s) or spare.pop(0) for s in sources}
SURFACE, INK, MUTED, GRIDLINE, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs-dir", default=DEFAULT_GRAPHS_DIR, help="raw/emb/concept/salient source")
    p.add_argument("--c2s-source", action="append", default=None,
                   help=f"name=graphs_dir:node_attr, repeatable (default {DEFAULT_C2S_SOURCES})")
    p.add_argument("--label-dict", default=DEFAULT_LABEL_DICT)
    p.add_argument("--k2model-path", default=DEFAULT_K2MODEL_PATH)
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--n-procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--masks-cache", default=os.path.join(DEFAULT_OUTPUTS_DIR, "labelfree_salient_masks.obj"))
    p.add_argument("--output", default=os.path.join(DEFAULT_OUTPUTS_DIR, "verifier_suite_results_v2.obj"))
    p.add_argument("--chart-prefix", default=os.path.join(DEFAULT_OUTPUTS_DIR, "verifier_suite_paired"))
    p.add_argument("--plot-only", action="store_true", help="replot from saved --output, no compute")
    args = p.parse_args()
    args.c2s_source = args.c2s_source or DEFAULT_C2S_SOURCES
    return args


def align_labels(sample_ids, X, label_dict):
    keep = [sid in label_dict for sid in sample_ids]
    missing = [sid for sid, k in zip(sample_ids, keep) if not k]
    if missing:
        print(f"  warning: dropping {len(missing)} samples missing from label_dict: {missing}")
    y = [label_dict[sid] for sid, k in zip(sample_ids, keep) if k]
    return X[keep], y


# --- label-free saliency (prospect + Otsu on every sample) ---------------------
_MODEL = None


def _init_worker(k2model_path):
    global _MODEL
    from utils import deserialize_model

    _MODEL = deserialize_model(k2model_path)


def _labelfree_mask(path):
    import c2s_process as c2sp
    from utils import binarize_graph_otsu, deserialize

    B = binarize_graph_otsu(_MODEL.prospect(deserialize(path)))
    return c2sp._sample_id_from_path(path), {n: bool(B.nodes[n]["emb"]) for n in B.nodes}


def compute_labelfree_masks(graphs_dir, k2model_path, n_procs, cache_path):
    """{sample_id: {node: bool}} for every graph, cached -- ~11s/graph serial."""
    import glob
    from multiprocessing import Pool

    from utils import deserialize, serialize

    if os.path.exists(cache_path):
        print(f"loading cached label-free masks from {cache_path}")
        return deserialize(cache_path)
    paths = sorted(glob.glob(os.path.join(graphs_dir, "*.obj")))
    print(f"prospecting {len(paths)} graphs on {n_procs} procs")
    with Pool(n_procs, initializer=_init_worker, initargs=(k2model_path,)) as pool:
        masks = dict(pool.imap_unordered(_labelfree_mask, paths, chunksize=2))
    serialize(masks, cache_path)
    return masks


# --- is_salient variants -------------------------------------------------------
def matched_subset_column(obs, score):
    """Asymmetric null: for each sample with salient labels, mark its top-n cells by
    `score` (n = its salient count); samples without labels stay all-False, so
    salient_hybrid falls back to all their cells, exactly like the original."""
    sample_id, is_salient = np.asarray(obs["sample_id"]), np.asarray(obs["is_salient"])
    out = np.zeros(len(obs), dtype=bool)
    for s in np.unique(sample_id[is_salient]):
        rows = np.flatnonzero(sample_id == s)
        n = is_salient[rows].sum()
        out[rows[np.argsort(-score[rows], kind="stable")[:n]]] = True
    return out


def build_variants(obs, masks, area, n_seeds, label_dict):
    labelfree = np.array([masks[s][n] for s, n in zip(obs["sample_id"], obs["node"])])
    variants = [("label", None, np.asarray(obs["is_salient"])), ("labelfree", None, labelfree)]
    variants.append(("null-area", None, matched_subset_column(obs, area)))
    by_concept = obs.assign(sample_id=obs["sample_id"].astype(str) + "|" + obs["concept"].astype(str))
    for seed in range(n_seeds):
        noise = np.random.default_rng(seed).random(len(obs))
        variants.append(("null-random", seed, matched_subset_column(obs, noise)))
        variants.append(("null-concept", seed, matched_subset_column(by_concept, noise)))

    # Self-check: null-concept keeps each sample's salient count per concept, only the cells change.
    salient_counts = lambda col: obs[col].groupby(["sample_id", "concept"]).size()
    assert salient_counts(variants[-1][2]).equals(salient_counts(np.asarray(obs["is_salient"]))), \
        "null-concept doesn't match the salient set's per-concept counts"
    # Near 1 => salient cells fill their concepts, so null-concept can barely differ from label.
    print(f"null-concept overlap with label salient cells: "
          f"{(variants[-1][2] & np.asarray(obs['is_salient'])).sum() / np.asarray(obs['is_salient']).sum():.3f}")

    # Self-check: the label-free rule must reproduce the stored labels wherever they exist.
    is_salient = np.asarray(obs["is_salient"])
    has_label = np.isin(obs["sample_id"], np.unique(obs["sample_id"][is_salient]))
    agree = (labelfree[has_label] == is_salient[has_label]).mean()
    print(f"label-free vs stored saliency agreement on class1_dir cells: {agree:.4f}")
    assert agree > 0.99, "label-free rule doesn't reproduce stored saliency -- wrong model/threshold?"
    for name, _, col in variants[:4]:
        frac = pd.Series(col).groupby(np.asarray(obs["sample_id"])).mean()
        y = frac.index.map(label_dict)
        print(f"  {name:12s} salient fraction: class1 {frac[y == 1].mean():.3f}, class0 "
              f"{frac[y == 0].mean():.3f} (0 => salient_hybrid uses all cells)")
    return variants


def main():
    args = parse_args()
    from utils import deserialize, serialize

    if args.plot_only:
        results = deserialize(args.output)
        label_dict = deserialize(args.label_dict)
        prevalence = np.mean([label_dict[s] for s in deserialize(args.masks_cache)])
        for metric in ("auroc", "auprc"):
            plot_paired(results, metric, f"{args.chart_prefix}_{metric}.png", args.cv, prevalence)
        print(f"saved charts to {args.chart_prefix}_{{auroc,auprc}}.png")
        return

    import c2s_process as c2sp
    import verifier_features as vf
    from train_verifiers import build_verifier_zoo

    label_dict = deserialize(args.label_dict)
    zoo = build_verifier_zoo()
    sprite_weights = vf.load_sprite_weights(args.k2model_path)
    print(f"sprite weights (k12 prospector kernel per concept): {sprite_weights}")
    masks = compute_labelfree_masks(args.graphs_dir, args.k2model_path, args.n_procs, args.masks_cache)

    area, obs = vf.load_node_attr(args.graphs_dir, "AREA_CELL")
    variants = build_variants(obs, masks, area.astype(float), args.n_seeds, label_dict)

    # (source name, feature kind, graphs_dir, attr) -- loaded one at a time to bound memory.
    sources = [("raw34d", "raw", args.graphs_dir, "raw"), ("emb512d", "emb", args.graphs_dir, "emb")]
    for spec in args.c2s_source:
        name, rest = spec.split("=", 1)
        graphs_dir, attr = rest.rsplit(":", 1)
        sources.append((f"c2s:{name}", "c2s", graphs_dir, attr))

    rows = []
    for source, kind, graphs_dir, attr in sources:
        print(f"loading {source} ({graphs_dir} :: {attr})")
        values, src_obs = vf.load_node_attr(graphs_dir, attr)
        assert src_obs[["sample_id", "node"]].equals(obs[["sample_id", "node"]]), f"row order mismatch: {source}"
        print(f"  {values.shape}")
        for arm, feature, cell_filter, scope, use_sprite in ARMS:
            if feature != kind:
                continue
            arm_variants = variants if cell_filter == "salient_hybrid" else [("none", None, obs["is_salient"])]
            for variant, seed, col in arm_variants:
                v_obs = obs.assign(is_salient=col)
                if scope is None:
                    sample_ids, X = c2sp.pool_sample_embeddings(values, v_obs, cell_filter=cell_filter)
                else:
                    sample_ids, X = vf.compute_patient_concept_features(
                        values, v_obs, cell_filter=cell_filter, centroid_scope=scope,
                        sprite_weights=sprite_weights if use_sprite else None,
                    )
                X, y = align_labels(sample_ids, X, label_dict)
                result = c2sp.run_cv_eval(X, y, zoo, cv=args.cv).iloc[0].drop("model").to_dict()
                rows.append({"arm": arm, "source": source, "variant": variant, "seed": seed, **result})
                print(f"  {arm} [{variant}{'' if seed is None else seed}]: "
                      f"AUROC {result['auroc_mean']:.3f}  AUPRC {result['auprc_mean']:.3f}")
        del values

    results = pd.DataFrame(rows)
    serialize(results, args.output)
    results.to_csv(args.output.replace(".obj", ".csv"), index=False)  # table view for the charts
    print(f"saved results to {args.output} (+ .csv)")
    prevalence = np.mean([label_dict[s] for s in masks])
    for metric in ("auroc", "auprc"):
        plot_paired(results, metric, f"{args.chart_prefix}_{metric}.png", args.cv, prevalence)
    print(f"saved charts to {args.chart_prefix}_{{auroc,auprc}}.png")


# --- chart ---------------------------------------------------------------------
def plot_paired(results, metric, output_path, cv=5, prevalence=0.5):
    """
    One row per arm. Each feature source gets one dot position per row (C2S rows hold
    one per model, dodged vertically). Saliency arms are a pair: filled = label-free,
    open = label-aware (original), joined by a line; small gray marks = asymmetric nulls.
    Non-saliency arms use no labels, so they're a single filled dot.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    col = f"{metric}_mean"
    sources = list(dict.fromkeys(results["source"]))  # first-seen order -> fixed color per source
    mk = source_markers(sources)
    score = results[results["variant"].isin(["none", "label"])].groupby("arm")[col].max()
    arms = score.sort_values().index.tolist()
    get = lambda arm, src, var: results[(results.arm == arm) & (results.source == src) & (results.variant == var)][col]

    fig, ax = plt.subplots(figsize=(10.5,0.48 * len(arms) + 1.8))
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    ring = dict(ms=8, mew=2, zorder=4)
    for i, arm in enumerate(arms):
        arm_sources = [s for s in sources if not get(arm, s, "none").empty or not get(arm, s, "label").empty]
        offsets = np.linspace(-0.22, 0.22, len(arm_sources)) if len(arm_sources) > 1 else [0.0]
        for y, src in zip(i + np.asarray(offsets), arm_sources):
            c, m = INK, mk[src]
            if not get(arm, src, "none").empty:
                ax.plot(get(arm, src, "none").iloc[0], y, m, color=c, mec=c, **ring)
                continue
            free, aware = get(arm, src, "labelfree").iloc[0], get(arm, src, "label").iloc[0]
            ax.plot([free, aware], [y, y], color=MUTED, linewidth=1.5, alpha=0.5, zorder=3)
            ax.plot(free, y, m, color=c, mec=c, **ring)
            ax.plot(aware, y, m, color=SURFACE, mec=c, **ring)
            ax.plot(get(arm, src, "null-random").mean(), y, "x", color=MUTED, ms=6, mew=1.5, zorder=3)
            ax.plot(get(arm, src, "null-area").iloc[0], y, "+", color=MUTED, ms=8, mew=1.5, zorder=3)
            ax.plot(get(arm, src, "null-concept").mean(), y, "D", color=MUTED, mec=SURFACE, ms=5, zorder=3)
    chance = 0.5 if metric == "auroc" else prevalence  # AUPRC chance = class-1 rate
    ax.axvline(chance, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(np.arange(len(arms)))
    ax.set_yticklabels([arm_label(a) for a in arms], color=INK)
    ax.set_ylim(-0.6, len(arms) - 0.4)
    lo = min(0.4, np.floor(min(results[col].min(), chance) * 20) / 20 - 0.02)  # never clip a dot
    ax.set_xlim(lo, 1.0)
    title = metric.upper()
    ax.set_xlabel(f"{title} (mean, {cv}-fold CV)", color=INK)
    ax.set_title(f"Verifier suite {title}: label-free vs label-aware saliency", color=INK, loc="left")
    handles = [Line2D([], [], marker=mk[s], ls="", color=INK, mec=INK, ms=8, label=s) for s in sources]
    handles += [
        Line2D([], [], marker="o", ls="", color=MUTED, mec=MUTED, ms=8, label="label-free (or no saliency)"),
        Line2D([], [], marker="o", ls="", color=SURFACE, mec=MUTED, mew=2, ms=8, label="label-aware (class-1 only)"),
        Line2D([], [], marker="x", ls="", color=MUTED, ms=6, mew=1.5, label="null: random cells, class-1 only"),
        Line2D([], [], marker="+", ls="", color=MUTED, ms=8, mew=1.5, label="null: largest cells, class-1 only"),
        Line2D([], [], color=MUTED, ls=(0, (4, 3)), label=f"chance ({chance:.2f})"),
    ]
    if (results["variant"] == "null-concept").any():  # absent from pre-v3 results
        handles.insert(-1, Line2D([], [], marker="D", ls="", color=MUTED, mec=SURFACE, ms=5,
                                  label="null: concept-matched, class-1 only"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.9 / fig.get_figheight(), 1, 1))
    fig.savefig(output_path, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
