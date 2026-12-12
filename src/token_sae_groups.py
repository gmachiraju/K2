"""
Group -> latent -> marker -> atlas cell type, for every SAE run by token_sae_features.py (token: atlas-only, mixed;
cell-level: trained on atlas / ours / mixed).
Per run and group g, the best *context* latent (token share < 0.9, not spelling-flagged) by training AUROC for g, from
two pools: shared latents only (fire in >= 0.1% of annotated atlas cells, so the atlas annotation rests on >= 50 cells)
and any origin. Reported for each pick:
  auroc     held-out AUROC for g (fold 0 of token_sae_features.py's split; selection used training samples only)
  markers   the latent's top-3 protein markers by |held-out r| (morphology excluded: sentences only hold proteins)
  hits      those markers whose sign matches g's signature: protein features of g's signed votes (up +, down -) and
            of its cohort z profile with |z| >= PROFILE_MIN (group_shortlist.csv)
  compart   atlas compartment of the latent (enrichment-weighted vote over its top-3 atlas cell types; epithelial =
            alveolar / airway / malignant / mesothelial), vs g's (epithelial if >= half its cells are epithelial).
            Only meaningful for shared latents.
Writes outputs/token_sae_groups.csv (run x pool x group) and prints a per-run comparison.

Usage: python src/token_sae_groups.py
"""
import json
import os
import re
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd

OUT = "/oak/stanford/groups/paragm/gautam/prospection/K2/notebooks/spatial-bio/outputs"
N_GROUPS, PROFILE_MIN = 12, 0.3
MORPH = {"AREA_CELL", "ECCENTRICITY", "MAJORAXISLENGTH", "MINORAXISLENGTH", "PERIMETER"}
EPITHELIAL = {"pulmonary alveolar type 1 cell", "pulmonary alveolar type 2 cell", "multiciliated epithelial cell",
              "club cell", "epithelial cell of lung", "malignant cell", "mesothelial cell"}  # mesothelium: keratin+
RUNS = [("atlas-only", "8192_panel_nophospho"), ("atlas-only", "8192_panel_nophospho-zpos"),
        ("atlas-only", "32768_nophospho"), ("atlas-only", "32768_nophospho-zpos")] + \
       [("mixed", f"{L}_mix{v}_{t}") for v, t in (("A", "nophospho"), ("B", "nophospho-zpos"))
        for L in (8192, 32768, 131072)] + \
       [(f"cell-{d}", f"{L}_cell{d}{v}_{t}") for v, t in (("A", "nophospho"), ("B", "nophospho-zpos"))
        for d in ("atlas", "ours", "mixed") for L in (8192, 32768)]  # cell-level SAEs (pythia_cell_sae.py; no words)


def compartment(top_cell_types):
    """'epithelial' / 'non-epithelial' by enrichment-weighted vote over 'name(4.4x);...'; None if unannotated."""
    if not isinstance(top_cell_types, str) or not top_cell_types:
        return None
    w = {True: 0.0, False: 0.0}
    for name, x in re.findall(r"([^;]+)\(([\d.]+)x\)", top_cell_types):
        w[name.strip() in EPITHELIAL] += float(x)
    return "epithelial" if w[True] > w[False] else "non-epithelial"


def signatures():
    """{group: {protein marker: +1/-1}} from votes and the cohort z profile."""
    gs = pd.read_csv(os.path.join(OUT, "group_shortlist.csv")).set_index("group")
    sig = {}
    for g, row in gs.iterrows():
        s = {}
        for col in ("profile_high", "profile_low"):
            for m, z in re.findall(r"([A-Z0-9_]+)\(([+-][\d.]+)\)", row[col] if isinstance(row[col], str) else ""):
                if abs(float(z)) >= PROFILE_MIN:
                    s[m] = int(np.sign(float(z)))
        for col, sgn in (("up", 1), ("down", -1)):
            for m in (row[col].split(";") if isinstance(row[col], str) else []):
                s[m] = sgn  # votes override the profile sign
        sig[g] = {m: v for m, v in s.items() if m not in MORPH}
    return sig, (gs.epithelial_frac >= 0.5).map({True: "epithelial", False: "non-epithelial"}).to_dict()


def pick(lat, g, pool):
    c = lat[lat.context & lat[f"auroc_tr_g{g}"].notna()]
    if pool == "shared":
        c = c[c.origin == "shared"]
    return None if c.empty else c.loc[c[f"auroc_tr_g{g}"].idxmax()]


def _self_check():
    assert compartment("mesothelial cell(9.4x);malignant cell(6.7x);pericyte(5.0x)") == "epithelial"
    assert compartment("non-classical monocyte(3.9x);classical monocyte(2.6x);pericyte(2.5x)") == "non-epithelial"
    assert compartment("CD8-positive, alpha-beta T cell(3.0x);club cell(2.0x)") == "non-epithelial"
    assert compartment(np.nan) is None


def main():
    _self_check()
    sig, gcomp = signatures()
    rows, summ = [], []
    for kind, run in RUNS:
        pre = "cell_sae_" if kind.startswith("cell") else "token_sae_"
        lat = pd.read_csv(os.path.join(OUT, f"{pre}{run}_latents.csv"))
        assert "origin" in lat and "auroc_tr_g0" in lat, f"{run}: rerun token_sae_features.py (missing new columns)"
        prot = [c for c in lat.columns if c.startswith("r_") and c[2:] not in MORPH]
        for pool in ("shared", "any"):
            for g in range(N_GROUPS):
                p = pick(lat, g, pool)
                if p is None:
                    continue
                r = p[prot].astype(float)
                top = r.abs().sort_values(ascending=False).index[:3]
                markers = [f"{c[2:]}({r[c]:+.2f})" for c in top]
                hits = [c[2:] for c in top if sig[g].get(c[2:]) == np.sign(r[c])]
                comp = compartment(p.top_cell_types)
                rows.append({"kind": kind, "run": run, "pool": pool, "group": g, "latent": int(p.latent),
                             "origin": p.origin, "auroc_train": p[f"auroc_tr_g{g}"], "auroc_heldout": p[f"auroc_g{g}"],
                             "frac_active": p.frac_active, "atlas_frac": p.atlas_frac, "token_marker": p.token_marker,
                             "markers": ";".join(markers), "signature": ";".join(f"{m}{'+' if v > 0 else '-'}"
                                                                                for m, v in sig[g].items()),
                             "hits": ";".join(hits), "atlas_compartment": comp, "group_compartment": gcomp[g],
                             "compartment_match": comp == gcomp[g] if comp else np.nan,
                             "atlas_cell_types": p.top_cell_types})
        s = json.load(open(os.path.join(OUT, f"{pre}{run}_summary.json")))
        d = pd.DataFrame([x for x in rows if x["run"] == run and x["pool"] == "shared"])
        da = pd.DataFrame([x for x in rows if x["run"] == run and x["pool"] == "any"])
        summ.append({"kind": kind, "run": run, "live": s["live"], "shared": s["shared"], "ours_only": s["ours_only"],
                     "luca_only": s["luca_only"], "probe": round(s["probe_bal_acc_sae"], 3),
                     "groups": len(d), "auc_med": round(d.auroc_heldout.median(), 3),
                     "auc>=0.7": int((d.auroc_heldout >= 0.7).sum()), "auc>=0.8": int((d.auroc_heldout >= 0.8).sum()),
                     "marker_hit": int((d.hits != "").sum()), "compart_ok": int(d.compartment_match.sum()),
                     "distinct": d.latent.nunique(),
                     "any_pool_ours_only": int((da.origin == "ours-only").sum()),
                     "any_auc_med": round(da.auroc_heldout.median(), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "token_sae_groups.csv"), index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summ).to_string(index=False))
    cols = ["group", "latent", "auroc_heldout", "frac_active", "markers", "hits", "atlas_compartment",
            "group_compartment", "atlas_cell_types"]
    for run in out.run.unique():
        print(f"\n=== {run} (shared pool)")
        print(out[(out.run == run) & (out.pool == "shared")][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
