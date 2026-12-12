"""
C2S input filtering: does a Pythia-160m sentence of the 10 short-listed markers beat sentences of
10 random markers (and how much does it lose vs full sentences)?

Reads outputs/symmetric_c2s_pythia-160m{,-shortlist,-rand0,-rand1,-rand2}{,_max}.csv written by
run_symmetric_saliency.py (--source-index 2, 5-8). Differences are paired by fold (same test
samples); the bound is one-sided 95% t (df = folds - 1). Writes input_filter_comparison.csv.
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
from scipy import stats

import run_verifier_suite as rvs

OUT_DIR = rvs.DEFAULT_OUTPUTS_DIR
FULL, SHORT, RANDS = "c2s:pythia-160m", "c2s:pythia-160m-shortlist", [f"c2s:pythia-160m-rand{i}" for i in range(3)]
VARIANTS = ["all", "prospector"]  # all cells; positive fold-kernel score cells (2x2 with saliency)


def main():
    files = [os.path.join(OUT_DIR, f"symmetric_{s.replace(':', '_')}{suffix}.csv")
             for s in [FULL, SHORT] + RANDS for suffix in ["", "_max"]]
    r = pd.concat(pd.read_csv(f) for f in files if os.path.exists(f))
    r = r[r.variant.isin(VARIANTS)]
    # one row per (source, arm, variant, fold); seeds only exist for null variants
    auc = r.groupby(["source", "arm", "variant", "fold"]).auroc.mean().unstack("fold")
    missing = {s for s in [FULL, SHORT] + RANDS} - set(auc.index.get_level_values("source"))
    assert not missing, f"missing results for {missing}"
    assert auc.notna().all().all() and auc.shape[1] == 5, "expected 5 folds for every source/arm/variant"

    rows = []
    for (arm, variant), g in auc.groupby(level=["arm", "variant"]):
        g = g.droplevel(["arm", "variant"])
        short, rand = g.loc[SHORT], g.loc[RANDS].mean()  # random sets averaged per fold
        for ref_name, ref in [("rand mean", rand), ("full sentences", g.loc[FULL])]:
            d = short - ref
            half = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"arm": arm, "variant": variant, "shortlist": short.mean(),
                         "rand0-2": " / ".join(f"{g.loc[s].mean():.3f}" for s in RANDS),
                         "full": g.loc[FULL].mean(), "vs": ref_name, "diff": d.mean(),
                         "lower95": d.mean() - half, "upper95": d.mean() + half,
                         "folds_shortlist_better": int((d > 0).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "input_filter_comparison.csv"), index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
