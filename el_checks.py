"""Additional occupation-clustered comparisons for the Economics Letters version."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def run(frame, fit, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    mask = frame.part_time.isna() & frame.quarter_n.between(3,11)
    cluster = "id_class2"
    time_fe = [("city_id","quarter_n"),("industry4n","quarter_n")]
    standard_fe = ["id",cluster,*time_fe]
    pair_fe = [("id",cluster),*time_fe]
    extra = ["id", "quarter_n", "city_id", "industry4n", "exposure"]
    paired = fit(frame,"wage_spread",["treatmentq_ie"],pair_fe,cluster,mask,iterations=60,
                 extra_cols=extra)
    # Use the exact set of rows surviving the pair-FE sample filters.
    required=["wage_spread","treatmentq_ie",cluster,*extra]
    valid_idx=frame.index[mask & frame[required].notna().all(axis=1)]
    common = frame.loc[valid_idx, required].reset_index(drop=True)
    keys = list(dict.fromkeys(required))
    # Duplicate ads can share all model variables. Pair-FE singleton removal
    # acts on fixed-effect groups and therefore retains or removes them together.
    used = pd.MultiIndex.from_frame(paired["sample"][keys])
    match = pd.MultiIndex.from_frame(common[keys]).isin(used)
    match_idx=valid_idx[match]
    assert len(match_idx)==paired["N"]
    additive = fit(frame,"wage_spread",["treatmentq_ie"],standard_fe,cluster,
                   frame.index.isin(match_idx) & mask,iterations=60,extra_cols=extra)
    assert additive["N"] == paired["N"]
    rows=[]
    for label,res in [("Additive FE on pair sample",additive),("Firm-by-occupation FE",paired)]:
        b,se=float(res["beta"][0]),float(res["se"][0])
        g=res["sample"][cluster].nunique()
        crit=t.ppf(.975,g-1)
        rows.append((label,b,se,b-crit*se,b+crit*se,2*t.sf(abs(b/se),g-1),res["N"],g))
    pd.DataFrame(rows,columns=["Specification","Estimate","SE","CI low","CI high","p","N","Clusters"]).to_csv(
        root/"EL_pair_fixed_effects.csv",index=False)
