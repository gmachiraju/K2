"""
ROC and PR curves for the elasticnet verifier across the same 5-fold CV split
train_verifiers.py reports AUROC/AUPRC for -- run_cv_eval only returns aggregate
scores (via cross_validate), so this redoes the CV loop manually to keep per-fold
predicted probabilities for plotting.
"""
import argparse
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold

import c2s_process as c2sp
from train_verifiers import DEFAULT_GRAPHS_DIR, DEFAULT_LABEL_DICT, build_verifier_zoo, load_embeddings

MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
MEAN_COLOR = "#2a78d6"
MEAN_BAND = "#9ec5f4"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs-dir", default=DEFAULT_GRAPHS_DIR)
    p.add_argument("--label-dict", default=DEFAULT_LABEL_DICT)
    p.add_argument("--cell-filter", choices=["all", "salient"], default="all")
    p.add_argument("--pooling", choices=["mean", "max"], default="mean")
    p.add_argument("--cv", type=int, default=5)
    p.add_argument(
        "--output",
        default="/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs/elasticnet_cv_curves.png",
    )
    return p.parse_args()


def main():
    args = parse_args()

    from utils import deserialize

    print(f"loading embeddings from {args.graphs_dir}")
    embeddings, obs = load_embeddings(args.graphs_dir)
    sample_ids, pooled = c2sp.pool_sample_embeddings(
        embeddings, obs, cell_filter=args.cell_filter, pooling=args.pooling
    )
    label_dict = deserialize(args.label_dict)
    keep = [sid in label_dict for sid in sample_ids]
    sample_ids = [sid for sid, k in zip(sample_ids, keep) if k]
    X = pooled[keep]
    y = np.array([label_dict[sid] for sid in sample_ids])
    print(f"pooled to X={X.shape}, {y.sum()} positive / {len(y)} total")

    estimator = build_verifier_zoo()["elasticnet"]
    skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)

    mean_fpr = np.linspace(0, 1, 100)
    mean_recall = np.linspace(0, 1, 100)
    tprs, roc_aucs = [], []
    precisions, aps = [], []

    for train_idx, test_idx in skf.split(X, y):
        clf = clone(estimator)
        clf.fit(X[train_idx], y[train_idx])
        proba = clf.predict_proba(X[test_idx])[:, 1]

        fpr, tpr, _ = roc_curve(y[test_idx], proba)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        roc_aucs.append(auc(fpr, tpr))

        prec, rec, _ = precision_recall_curve(y[test_idx], proba)
        precisions.append(np.interp(mean_recall, rec[::-1], prec[::-1]))
        aps.append(average_precision_score(y[test_idx], proba))

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    mean_auc, std_auc = np.mean(roc_aucs), np.std(roc_aucs)

    mean_precision = np.mean(precisions, axis=0)
    std_precision = np.std(precisions, axis=0)
    mean_ap, std_ap = np.mean(aps), np.std(aps)
    prevalence = y.mean()

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 5))

    for ax in (ax_roc, ax_pr):
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color=GRIDLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(BASELINE)
        ax.tick_params(colors=MUTED)

    for tpr in tprs:
        ax_roc.plot(mean_fpr, tpr, color=MUTED, alpha=0.3, linewidth=1)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1.5, label="Chance")
    ax_roc.plot(mean_fpr, mean_tpr, color=MEAN_COLOR, linewidth=2.5, label=f"Mean ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})")
    ax_roc.fill_between(
        mean_fpr, np.clip(mean_tpr - std_tpr, 0, 1), np.clip(mean_tpr + std_tpr, 0, 1),
        color=MEAN_BAND, alpha=0.4, label="± 1 std",
    )
    ax_roc.set_xlabel("False Positive Rate", color="#0b0b0b")
    ax_roc.set_ylabel("True Positive Rate", color="#0b0b0b")
    ax_roc.set_title(f"ROC — elasticnet, {args.cv}-fold CV", color="#0b0b0b")
    ax_roc.legend(loc="lower right", fontsize=9, frameon=False)

    for prec in precisions:
        ax_pr.plot(mean_recall, prec, color=MUTED, alpha=0.3, linewidth=1)
    ax_pr.axhline(prevalence, linestyle="--", color=MUTED, linewidth=1.5, label=f"No-skill (prevalence = {prevalence:.2f})")
    ax_pr.plot(mean_recall, mean_precision, color=MEAN_COLOR, linewidth=2.5, label=f"Mean PR (AP = {mean_ap:.3f} ± {std_ap:.3f})")
    ax_pr.fill_between(
        mean_recall, np.clip(mean_precision - std_precision, 0, 1), np.clip(mean_precision + std_precision, 0, 1),
        color=MEAN_BAND, alpha=0.4, label="± 1 std",
    )
    ax_pr.set_xlabel("Recall", color="#0b0b0b")
    ax_pr.set_ylabel("Precision", color="#0b0b0b")
    ax_pr.set_title(f"Precision-Recall — elasticnet, {args.cv}-fold CV", color="#0b0b0b")
    ax_pr.legend(loc="upper right", fontsize=9, frameon=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"saved to {args.output}")
    print(f"AUROC = {mean_auc:.3f} ± {std_auc:.3f}, AUPRC = {mean_ap:.3f} ± {std_ap:.3f}")


if __name__ == "__main__":
    main()
