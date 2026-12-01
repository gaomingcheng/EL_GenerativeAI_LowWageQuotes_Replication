"""Compare the two quotes and the low-quote share within the same ads."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def run(postings, fit, root):
    root = Path(root)
    q = 'quarter_n'
    occ = 'id_class2'
    x = ['treatmentq_ie']
    fixed = ['id', occ, ('city_id', q), ('industry4n', q)]
    pair_fixed = [('id', occ), ('city_id', q), ('industry4n', q)]
    full = postings.part_time.isna() & postings[q].between(3, 11)
    l, u = 'lowest_salary', 'highest_salary'
    logged = postings[l].astype(float)
    data = postings.assign(log_gap=postings[u].astype(float) - logged,
                           low_quote=np.where(logged.notna(), np.expm1(logged).round(2).le(8000), np.nan),
                           row_index=np.arange(len(postings)))
    rows = []
    for label, fes in [('Baseline', fixed), ('Firm-by-occupation effects', pair_fixed)]:
        mask = full & data[[l, u]].notna().all(axis=1)
        seen = None
        for measure, field in [('Log minimum', l), ('Log maximum', u), ('Log gap', 'log_gap'), ('Low quote', 'low_quote')]:
            result = fit(data, field, x, fes, occ, mask, iterations=60, extra_cols=['row_index'])
            ids = result['sample'].row_index.to_numpy()
            if seen is None:
                seen = ids
            else:
                np.testing.assert_array_equal(ids, seen)
            n_clusters = result['sample'][occ].nunique()
            estimate = float(result['beta'][0])
            se = float(result['se'][0])
            ci = se * t.ppf(.975, n_clusters-1)
            rows.append((label, measure, estimate, se, estimate-ci, estimate+ci, 2*t.sf(abs(estimate/se), n_clusters-1),len(ids),n_clusters))
    common = data.row_index.isin(seen)
    result = fit(data, 'low_quote', x, fixed, occ, common, iterations=60,
                 extra_cols=['row_index'])
    np.testing.assert_array_equal(result['sample'].row_index.to_numpy(), seen)
    n_clusters = result['sample'][occ].nunique()
    estimate, se = float(result['beta'][0]), float(result['se'][0])
    ci = se * t.ppf(.975, n_clusters-1)
    rows.append(('Separate effects on pair sample', 'Low quote', estimate, se,
                 estimate-ci, estimate+ci, 2*t.sf(abs(estimate/se), n_clusters-1),
                 result['N'], n_clusters))
    labels=['Specification','Outcome','Estimate','SE','CI low','CI high','p','N','Clusters']
    out=pd.DataFrame(rows,columns=labels)
    for _, g in out.groupby('Specification',sort=False):
        g=g.set_index('Outcome').Estimate
        if 'Log gap' in g:
            np.testing.assert_allclose(g['Log maximum']-g['Log minimum'], g['Log gap'], atol=1e-8)
    out.to_csv(root/'EL_quote_components.csv',index=False)
