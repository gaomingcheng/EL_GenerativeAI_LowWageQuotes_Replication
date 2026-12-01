"""Supplementary scale and common-support estimates for the letter."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from table_statistics import absorbed_rank, adjusted_r2


def run(frame, fit, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lower = np.expm1(frame.lowest_salary.to_numpy(dtype=np.float64))
    upper = np.expm1(frame.highest_salary.to_numpy(dtype=np.float64))
    d = frame.assign(log_geometric_midpoint=(frame.highest_salary + frame.lowest_salary)/2,
                     midpoint_scaled_width=2*np.tanh(frame.wage_spread/2),
                     monthly_gap_cny=upper-lower,
                     log_wage_ratio=np.log(upper)-np.log(lower))
    base = d.part_time.isna() & d.quarter_n.between(3,11)
    fields=["id","id_class2","city_id","industry4n","quarter_n","exposure",
            "post2","wage_spread","treatmentq_ie"]
    matched = base & d[fields].notna().all(axis=1)
    sample = d.loc[matched,["id","id_class2","post2"]]
    pair_coverage = sample.groupby(["id","id_class2"]).post2.transform("nunique")
    common = d.index.isin(sample.index[pair_coverage.eq(2)])
    fes = ["id","id_class2",("city_id","quarter_n"),("industry4n","quarter_n")]
    rows=[]
    for label,y,mask in [
        ("Log arithmetic midpoint plus one","salary",base),
        ("Monthly gap in CNY","monthly_gap_cny",base),
        ("Log ratio without the one-yuan offset","log_wage_ratio",base),
        ("Log geometric midpoint","log_geometric_midpoint",base),
        ("Width over arithmetic midpoint","midpoint_scaled_width",base),
        ("Firm–occupation pairs present before and after","wage_spread",matched & common),
    ]:
        res=fit(d,y,["treatmentq_ie"],fes,"id_class2",mask,iterations=60,extra_cols=["exposure"])
        b,se=float(res["beta"][0]),float(res["se"][0])
        g=res["sample"].id_class2.nunique()
        ci=t.ppf(.975,g-1)*se
        residuals = res["residualized"][:, 0] - b * res["residualized"][:, 1]
        fit_score = adjusted_r2(res["sample"][y], residuals, absorbed_rank(res["codes"]) + 1)
        rows.append((label,b,se,b-ci,b+ci,2*t.sf(abs(b/se),g-1),res["N"],g,fit_score))
    pd.DataFrame(rows, columns=["Outcome or restriction","Estimate","SE","CI low","CI high","p","N","Clusters","Adjusted R2"]).to_csv(
        root/"EL_outcome_and_support_checks.csv",index=False)
