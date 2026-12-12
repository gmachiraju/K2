"""
Supplementary Figure 2 (layout: docs/.../figure-layouts/a2.png). No refitting.
  A  cosine distance between the mean salient and the mean non-salient cell within each of the 12 cell groups vs
     within each of the 12 k-means clusters (Step5 cells 157-173; res_dict_cd_sal.obj, 12 values per violin)
  B  Step9's own ROC plot (cell 148 output, extracted from the notebook as a raster): ElasticNet / XGBoost / MLP and
     label-permuted refits, test split 80/20 by cell. Positives = salient cells (class-1 samples only), negatives =
     an equal-size random sample of class-0 cells, so the task partly separates the two patient classes. Step9's
     shuffle before the split is unseeded, so the curves can't be recomputed from the saved models; left as is.
Writes figures/figA2_salience.{pdf,png}.

Usage: python src/fig_a2.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np

import fig_common as fc

DATA = "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung/top_model_results_final"
STEP9 = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/Step9-KnowledgeDistill.ipynb"
ROC_CELL = 148


def step9_roc_png():
    """The PNG output of Step9's ROC cell, decoded."""
    import base64
    import io
    import json

    import matplotlib.image as mpimg

    outs = json.load(open(STEP9))["cells"][ROC_CELL]["outputs"]
    png = next(o["data"]["image/png"] for o in outs if "image/png" in o.get("data", {}))
    return mpimg.imread(io.BytesIO(base64.b64decode(png)), format="png")


def cosine_points():
    from utils import deserialize

    d = deserialize(os.path.join(DATA, "res_dict_cd_sal.obj"))
    pts = {k: np.array([d[(k, i, "salbin", "non-salient", k, i, "salbin", "salient")] for i in range(12)], dtype=float)
           for k in ("cluster", "concept")}
    assert all(np.isfinite(v).all() and (v > 0).all() for v in pts.values())
    return pts


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    pts = cosine_points()
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.9], "wspace": 0.25})
    sns.violinplot(data=[pts["cluster"], pts["concept"]], ax=axA, palette=["#8b2a22", "#7f7f7f"], log_scale=True, cut=2)
    axA.set_xticks([0, 1], ["Within\nclusters", "Within\ngroups"])
    axA.set_ylabel("Cosine distance (mean salient vs mean non-salient)", fontsize=8.5)
    axA.set_title("Salient vs non-salient cells", fontsize=10)
    print("median cosine distance: clusters %.2e, groups %.2e" % (np.median(pts["cluster"]), np.median(pts["concept"])))
    axB.imshow(step9_roc_png())
    axB.axis("off")
    axA.tick_params(labelsize=8)
    for ax, letter, x in ((axA, "A", -0.12), (axB, "B", -0.02)):
        ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=16, fontweight="bold")
    for ext in ("pdf", "png"):
        out = os.path.join(fc.FIG_DIR, f"figA2_salience.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    plot()
