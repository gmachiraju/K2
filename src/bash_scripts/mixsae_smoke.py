# Smoke test for annotate/apply on the mixed token SAEs (2026-11-27).
# 1) annotate the B-mix smoke checkpoint on 2,000 atlas cells (exercises stored atlas z-stats + panel);
# 2) apply the largest SAE (131072_mixA) to the smallest sample; check the sparse output, then delete both outputs.
import os, sys
import numpy as np
sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")
import c2s_process as c2sp
import pythia_token_sae as t
MARKERS = "AKT,AMPHIREGULIN,BETA_CATENIN,BETA_TUBULIN,CA9,CK5,CK7,CMET,CYCLIN_B,ECAD,EGFR,ERK,HER2,IGF1R,NAKATPASE,P21,P4EBP1,PANKERATIN,PGSK3BETA,PHISTONEH3,PTEN,RRM1,S6,STAT3,VGFR2"
t._self_check()
sys.argv = ["x", "annotate", "--latents", "8192", "--run", "_mixB_smoke", "--batch", "128", "--annot-cells", "2000"]
t.main()
import pandas as pd
ann_path = os.path.join(t.OUT, "pythia_token_sae_8192_mixB_smoke_atlas_annot.csv")
ann = pd.read_csv(ann_path)
assert len(ann) == 8192 and (ann.frac_cells_firing > 0).sum() > 0
print("annot OK; example:", ann.sort_values("frac_cells_firing").iloc[-1].to_dict())
os.remove(ann_path)
orig = c2sp.list_unique_sample_paths
c2sp.list_unique_sample_paths = lambda *a, **k: [min(orig(*a, **k), key=lambda p: os.path.getsize(p[1]))]
sys.argv = ["x", "apply", "--latents", "131072", "--run", "_mixA", "--tag", "smoketest", "--batch", "64",
            "--top-features", MARKERS, "--marker-transform", "none"]
t.main()
import scipy.sparse as sp
path = os.path.join(t.OUT, "pythia_token_sae_131072_mixA_smoketest_cells.npz")
f = np.load(path)
M = sp.csr_matrix((f["max_act"].astype(np.float32), f["col"], f["indptr"]), shape=(len(f["node"]), int(f["n_latents"])))
nnz = M.getnnz(1)
assert M.shape[1] == 131072 and nnz.min() > 0 and (M.data > 0).all()
print(f"apply OK cells {M.shape[0]}  nnz/cell mean {nnz.mean():.1f}  latents used {len(np.unique(f['col']))}")
os.remove(path)
