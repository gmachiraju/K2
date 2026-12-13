"""
Clinical AJCC stage, histology, censoring-sensitivity, and Cox proportional hazards validation
of the out-of-fold prospector flagged fraction (score > 0; class 1 = >=5-year survival,
class 0 = <5-year survival/follow-up) on the 254-patient NSCLC CellDIVE cohort.

Usage:
  python src/clinical_stage_validation.py
"""
import os
import sys

sys.path.insert(1, "/oak/stanford/groups/paragm/gautam/prospection/K2/src")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.duration.hazard_regression import PHReg

import fig_common as fc

CLINICAL_CSV = os.path.join(fc.HAZY_DATA, "GE_Lung", "full_clinical.csv")
META_PKL = os.path.join(fc.OUT, "optionA_sign", "cell_salience_table.pkl")
OUT_CSV = os.path.join(fc.OUT, "optionA_sign", "clinical_stage_validation.csv")


def main():
    lbl = pd.read_csv(CLINICAL_CSV)
    meta = pd.read_pickle(META_PKL)

    samp = meta.groupby("sample_id").agg(
        label=("label", "first"),
        frac_saved=("sign_saved", "mean"),
        frac_ho=("sign_ho", "mean"),
        **{f"g{g}": ("group", lambda s, g=g: (s == g).mean()) for g in range(12)},
    ).reset_index().merge(lbl, left_on="sample_id", right_on="Unique.ID.", how="left")

    assert (samp["label"] == samp["survival5"]).all(), "label_dict must match survival5"
    samp["stage_ord"] = samp["AJCC.2007.Stage"].map(
        {"IA": 1, "IB": 1, "IIA": 2, "IIB": 2, "IIIA": 3, "IIIB": 3, "IV": 4}
    )

    dfm = samp.dropna(subset=["stage_ord", "Age", "sex", "pathology"]).copy()
    dfm["is_A"] = (dfm["pathology"] == "A").astype(float)
    dfm["is_S"] = (dfm["pathology"] == "S").astype(float)
    dfm["frac_ho_z"] = (dfm["frac_ho"] - dfm["frac_ho"].mean()) / dfm["frac_ho"].std()
    dfm["age_z"] = (dfm["Age"] - dfm["Age"].mean()) / dfm["Age"].std()

    rows = []
    # Within-stage AUROC
    for st_name, mask in [
        ("Stage I", dfm["stage_ord"] == 1),
        ("Stage II", dfm["stage_ord"] == 2),
        ("Stage III-IV", dfm["stage_ord"] >= 3),
    ]:
        sub = dfm[mask]
        auc = float(roc_auc_score(sub["label"], sub["frac_ho"]))
        rows.append({"analysis": f"within_stage_{st_name}", "n": len(sub), "metric": "AUROC", "value": auc, "p": np.nan})

    # Multivariable logit (all staged n=253)
    X_mv = sm.add_constant(dfm[["frac_ho_z", "stage_ord", "is_A", "is_S", "age_z", "sex"]])
    res_mv = sm.Logit(dfm["label"], X_mv).fit(disp=False)
    rows.append({
        "analysis": "multivar_logit_all_staged",
        "n": len(dfm),
        "metric": "OR_per_SD_frac_ho",
        "value": float(np.exp(res_mv.params["frac_ho_z"])),
        "p": float(res_mv.pvalues["frac_ho_z"]),
    })

    # Excluding 61 early-censored (<60m & event==0)
    dfu = dfm[(dfm["survival"] >= 60) | (dfm["event"] == 1)].copy()
    X_u = sm.add_constant(dfu[["frac_ho_z", "stage_ord", "is_A", "is_S", "age_z", "sex"]])
    res_u = sm.Logit(dfu["label"], X_u).fit(disp=False)
    rows.append({
        "analysis": "multivar_logit_excl_early_censored",
        "n": len(dfu),
        "metric": "OR_per_SD_frac_ho",
        "value": float(np.exp(res_u.params["frac_ho_z"])),
        "p": float(res_u.pvalues["frac_ho_z"]),
    })

    # Cox PH (continuous survival months + event)
    cox_uni = PHReg(dfm["survival"], dfm[["frac_ho_z"]], status=dfm["event"]).fit()
    cox_mv = PHReg(dfm["survival"], dfm[["frac_ho_z", "stage_ord", "is_A", "is_S", "age_z", "sex"]], status=dfm["event"]).fit()
    rows.append({
        "analysis": "cox_univariate",
        "n": len(dfm),
        "metric": "HR_per_SD_frac_ho",
        "value": float(np.exp(cox_uni.params[0])),
        "p": float(cox_uni.pvalues[0]),
    })
    rows.append({
        "analysis": "cox_multivariable",
        "n": len(dfm),
        "metric": "HR_per_SD_frac_ho",
        "value": float(np.exp(cox_mv.params[0])),
        "p": float(cox_mv.pvalues[0]),
    })
    rows.append({
        "analysis": "cox_multivariable_stage",
        "n": len(dfm),
        "metric": "HR_per_stage",
        "value": float(np.exp(cox_mv.params[1])),
        "p": float(cox_mv.pvalues[1]),
    })

    # 5-fold CV incremental AUROC over clinical covariates
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    X_st = dfm[["stage_ord", "is_A", "is_S", "age_z", "sex"]].to_numpy()
    X_both = dfm[["frac_ho", "stage_ord", "is_A", "is_S", "age_z", "sex"]].to_numpy()
    y_m = dfm["label"].to_numpy()
    a_st, a_both = [], []
    for tr, te in skf.split(X_st, y_m):
        p1 = LogisticRegression(C=1.0).fit(X_st[tr], y_m[tr]).predict_proba(X_st[te])[:, 1]
        p2 = LogisticRegression(C=1.0).fit(X_both[tr], y_m[tr]).predict_proba(X_both[te])[:, 1]
        a_st.append(roc_auc_score(y_m[te], p1))
        a_both.append(roc_auc_score(y_m[te], p2))
    rows.append({"analysis": "cv5_clinical_only", "n": len(dfm), "metric": "AUROC", "value": float(np.mean(a_st)), "p": np.nan})
    rows.append({"analysis": "cv5_clinical_plus_frac_ho", "n": len(dfm), "metric": "AUROC", "value": float(np.mean(a_both)), "p": np.nan})

    # Continuous survival Spearman
    sp = spearmanr(samp["frac_ho"], samp["survival"])
    rows.append({"analysis": "spearman_survival_months", "n": len(samp), "metric": "rho", "value": float(sp.statistic), "p": float(sp.pvalue)})

    # Opposite polarity (score < 0) and destructive-hub decomposition (Group 10 vs Group 8)
    neg_samp = meta.groupby("sample_id").agg(frac_neg=("score_ho", lambda s: (s < 0).mean())).reset_index()
    dfm = dfm.merge(neg_samp, on="sample_id", how="left")
    for name, col in [
        ("cox_mv_score_lt0", "frac_neg"),
        ("cox_mv_group10", "g10"),
        ("cox_mv_group8", "g8"),
    ]:
        z = (dfm[col] - dfm[col].mean()) / dfm[col].std()
        c_m = PHReg(dfm["survival"], pd.concat([z.rename("z"), dfm[["stage_ord", "is_A", "is_S", "age_z", "sex"]]], axis=1), status=dfm["event"]).fit()
        rows.append({"analysis": name, "n": len(dfm), "metric": "HR_per_SD", "value": float(np.exp(c_m.params[0])), "p": float(c_m.pvalues[0])})

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(out.to_string(index=False))
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
