"""
Shared inputs for the paper's figure scripts (fig2.py, fig3.py).

cell_table(): one row per cell of all 254 samples -- sample_id, node, label, cell_type, group
(prospector concept), cluster (k-means on the 34 raw features, as in Step5), salient (the stored
salient group of class-1 samples; NaN otherwise, as in Step4). Built once from GRAPHS_DIR (class-1
graphs there are the k12r5fc concept overlays and carry `salient`) and cached as CELL_TABLE.
"""
import glob
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
from matplotlib import cm, colors

HAZY_DATA = "/oak/stanford/groups/paragm/hazy_backup/data_envs/gmachi/datasets/celldive_lung"
HAZY_CODE = "/oak/stanford/groups/paragm/hazy_backup/code/gmachi/prospection/K2/notebooks/spatial-bio/outputs"
GRAPHS_DIR = "/oak/stanford/groups/paragm/gautam/c2s_graphs"
OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
FIG_DIR = "/oak/stanford/groups/paragm/gautam/prospection/K2/docs/Springer_Nature_LaTeX_Template/figures"
CELL_TABLE = os.path.join(OUT, "fig_cell_table.pkl")
EXAMPLE_SAMPLE = 87  # Step6's example tissue

# colors exactly as in utils.py / Step4-7
GROUP_CMAP = colors.ListedColormap(cm.tab20.colors + cm.Pastel2.colors, name="tab40")
GROUP_CMAP.set_bad(color="lightgray")
GROUP_COLORS = [GROUP_CMAP(i) for i in range(12)]
CELL_TYPE_COLORS = ["thistle", "orchid"]  # cell types 1, 2
CLASS0_COLOR = "#1a1a1a"  # class 0 (<5-year survival / mortality-salient)
CLASS1_COLOR = "#C99700"  # class 1 (>=5-year survival / survival-salient; rich gold)
SALIENCE_COLORS = ["lightgray", CLASS1_COLOR]  # non-salient (score <= 0), survival-salient (score > 0)
SIGNED_SALIENCE_COLORS = [CLASS0_COLOR, "lightgray", CLASS1_COLOR]  # mortality-salient (<0), neutral (=0), survival-salient (>0)
CLASS_COLORS = [CLASS0_COLOR, CLASS1_COLOR]  # class 0 (<5-yr), class 1 (>=5-yr)
OUTCOME_CMAP = colors.LinearSegmentedColormap.from_list(
    "outcome_kwg", [CLASS0_COLOR, "#FFFFFF", CLASS1_COLOR], N=256
)
MOL_CMAP = colors.LinearSegmentedColormap.from_list(
    "mol_bwr_muted", ["#2D6DB5", "#FFFFFF", "#C8312B"], N=256
)
CLUSTER_COLOR = "#4d4d4d"


def sample_id(path):
    return int(os.path.basename(path).split("_")[0].split(".")[0].lstrip("S"))


def cell_table(rebuild=False):
    if os.path.exists(CELL_TABLE) and not rebuild:
        return pd.read_pickle(CELL_TABLE)
    from utils import deserialize

    label_dict = deserialize(os.path.join(HAZY_DATA, "processed", "label_dict.obj"))
    kmeans = deserialize(os.path.join(HAZY_DATA, "kmeans_on_raw_final.obj"))
    parts = []
    for path in sorted(glob.glob(os.path.join(GRAPHS_DIR, "*.obj"))):
        G, sid = deserialize(path), sample_id(path)
        nodes = list(G.nodes)
        a = G.nodes
        parts.append(pd.DataFrame({
            "sample_id": sid, "node": nodes, "label": int(label_dict[sid]),
            "cell_type": [a[n]["cell_type"] for n in nodes],
            "group": [int(a[n]["concept"]) for n in nodes],
            "cluster": kmeans.predict(np.stack([a[n]["raw"] for n in nodes])),
            "salient": [a[n].get("salient", np.nan) for n in nodes]}))
        print(f"  {path}: {len(nodes)} cells", flush=True)
    df = pd.concat(parts, ignore_index=True)
    # self-check: salience is stored only for class-1 samples, as Step4's analyses assume
    assert df.loc[df.label == 0, "salient"].isna().all() and df.loc[df.label == 1, "salient"].notna().any()
    df.to_pickle(CELL_TABLE)
    return df


if __name__ == "__main__":
    t = cell_table(rebuild=True)
    print(t.shape, t.groupby("label").sample_id.nunique().to_dict())
