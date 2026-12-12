"""
Per-group feature short-lists for Results 3.7, from the analyses behind Figs. 4, 5, A3 and A4. For each salient cell
group g and feature f, three signed votes (+1 / -1 / 0), all about g's salient cells:
  beta      Fig. 4: f is among g's top k_g features by |beta| (one-vs-rest elastic net); vote = sign(beta).
            k_g = the AIC elbow of Fig. A4 (outputs/feature_shortlist.csv); groups without an AIC curve use K_DEFAULT
  volcano   Fig. A3: f is significant (salient cells of g vs all non-salient cells); vote = sign(log2FC)
  coupling  Fig. 5: |mean hexbin r(Prob_g, f)| >= COUPLING_MIN; vote = sign(r)
f is short-listed "up" (or "down") for g when at least two votes are +1 (or -1). Also reported per group, for
describing the cells (not used for selection): the epithelial fraction and cohort z-score marker profile of all of
the group's cells (prospector_evidence.py), and salient-cell count.
Caveats: Step9's model was fit with a by-cell split and saw salient labels from all samples, and Prob_g is a
function of the cell's own features, so coupling partly restates the betas in space. Descriptive, not predictive.
Writes outputs/group_shortlist.csv (one row per group) and outputs/group_shortlist_votes.csv (group, feature,
n_up, n_down: number of +1 / -1 votes; Fig. A5).

Usage: python src/group_shortlist.py
"""
import glob
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

from utils import deserialize

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
COUPLING_DIR = "/oak/stanford/groups/paragm/gautam/outputs"
K_DEFAULT, COUPLING_MIN, N_PROFILE = 8, 0.4, 4


def votes(beta, k, volcano, coupling):
    """(3, n_features) signed votes for one group."""
    vb = np.zeros(len(beta))
    top = np.argsort(-np.abs(beta))[:k]
    vb[top] = np.sign(beta[top])
    vv = np.where(volcano["sig"], np.sign(volcano["log2fc"]), 0)
    vc = np.where(np.abs(coupling) >= COUPLING_MIN, np.sign(coupling), 0)
    return np.stack([vb, vv, vc])


def _self_check():
    v = votes(np.array([3.0, -2.0, 0.5]), 2, {"sig": np.array([True, True, False]), "log2fc": np.array([1.0, -1, 1])},
              np.array([0.5, 0.1, 0.9]))
    assert v.tolist() == [[1, -1, 0], [1, -1, 0], [1, 0, 1]]
    assert ((v == 1).sum(0) >= 2).tolist() == [True, False, False] and ((v == -1).sum(0) >= 2).tolist() == [False, True, False]


def main():
    _self_check()
    betas = pd.read_csv(os.path.join(OUT, "fig4_group_coef_heatmap_betas.csv"), index_col=0)
    feats = list(betas.columns)
    vol = pd.read_csv(os.path.join(OUT, "volcano_stats_by_group.csv"))
    aic_k = pd.read_csv(os.path.join(OUT, "feature_shortlist.csv")).groupby("group").aic_k.first().to_dict()
    mats = [deserialize(p) for p in sorted(glob.glob(os.path.join(COUPLING_DIR, "*.mat")))]
    coup = pd.DataFrame(np.mean([m.reindex(index=mats[0].index, columns=feats).to_numpy() for m in mats], 0),
                        index=mats[0].index, columns=feats)
    prof = pd.read_csv(os.path.join(OUT, "prospector_evidence_concept_markers.csv"), index_col=0)
    rows, vote_rows = [], []
    for g in range(12):
        k = int(aic_k.get(g, K_DEFAULT))
        vg = vol[vol.group == g].set_index("feature").reindex(feats)
        v = votes(betas.loc[f"Group {g}"].to_numpy(), k, vg, coup.loc[f"Prob_{g}"].to_numpy())
        vote_rows += [{"group": g, "feature": f, "n_up": int(u), "n_down": int(d)}
                      for f, u, d in zip(feats, (v == 1).sum(0), (v == -1).sum(0))]
        z = prof.loc[g, feats].sort_values()
        rows.append({"group": g, "k": k, "k_from_aic": g in aic_k, "salient_n": int(vg.n_case.iloc[0]),
                     "epithelial_frac": prof.loc[g, "epithelial_frac"], "n_cells": int(prof.loc[g, "n_cells"]),
                     "up": ";".join(f for f, s in zip(feats, (v == 1).sum(0) >= 2) if s),
                     "down": ";".join(f for f, s in zip(feats, (v == -1).sum(0) >= 2) if s),
                     "conflict": ";".join(f for f, a, b in zip(feats, (v == 1).any(0), (v == -1).any(0)) if a and b),
                     "profile_high": ";".join(f"{f}({x:+.2f})" for f, x in z[::-1][:N_PROFILE].items()),
                     "profile_low": ";".join(f"{f}({x:+.2f})" for f, x in z[:N_PROFILE].items())})
        r = rows[-1]
        print(f"group {g:2d} (k={k}, epi {r['epithelial_frac']:.0%}, salient n={r['salient_n']}): "
              f"UP {r['up'] or '-'} | DOWN {r['down'] or '-'} | conflict {r['conflict'] or '-'}")
    path = os.path.join(OUT, "group_shortlist.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(vote_rows).to_csv(os.path.join(OUT, "group_shortlist_votes.csv"), index=False)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
