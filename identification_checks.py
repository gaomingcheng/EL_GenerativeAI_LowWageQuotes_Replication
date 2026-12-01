"""Timing, firm-wide shocks, and other occupation-level exposures."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def run(postings, fit, root):
    root = Path(root)
    outcome = 'lowest_salary'
    occ = 'id_class2'
    time = 'quarter_n'
    treatment = 'treatmentq_ie'
    firm = 'id'
    always = [("city_id", time), ("industry4n", time)]
    base = [firm, occ, *always]
    eligible = postings.part_time.isna() & postings[time].between(3, 11)
    rows = []
    d = postings.assign(post_index=np.arange(len(postings)),
                        placebo=postings.exposure * postings[time].ge(5))
    d['low_minimum'] = np.where(d[outcome].notna(), np.expm1(d[outcome].astype(float)).round(2).le(8000), np.nan)
    additional = ['traditional_ai_exposure', 'covid_exposure']
    additional_post = [f'{x}_post' for x in additional]
    for previous, interacted in zip(additional, additional_post, strict=True):
        d[interacted] = d[previous] * d.post2

    def estimate(label, mask=eligible, regressors=(treatment,), fixed=base, extra=(), y=outcome):
        ans = fit(d, y, list(regressors), fixed, occ, mask,
                  iterations=60, extra_cols=extra)
        b, se = float(ans['beta'][0]), float(ans['se'][0])
        n_clusters = ans['sample'][occ].nunique()
        ci = t.ppf(.975, n_clusters - 1) * se
        rows.append((label, b, se, b-ci, b+ci, 2*t.sf(abs(b/se), n_clusters-1),
                     ans['N'], n_clusters))
        return ans

    original = estimate('Baseline', extra=('exposure', 'post_index'))
    restricted = eligible & d[additional].notna().all(axis=1)
    without = estimate('Baseline on exposure-control sample', restricted)
    with_controls = estimate('Traditional AI and pandemic exposure × Post', restricted,
                             regressors=(treatment, *additional_post))
    assert without['N'] == with_controls['N']
    firm_q = estimate('Firm × quarter fixed effects', fixed=[(firm, time), occ, *always],
                      extra=('post_index',))
    same = estimate('Baseline on firm-quarter sample', d.post_index.isin(firm_q['sample'].post_index))
    assert same['N'] == firm_q['N']
    estimate('Pre-expansion placebo, 2023Q1', eligible & d[time].lt(7), regressors=('placebo',))
    low_firm_q = estimate('Low quote: firm × quarter fixed effects', fixed=[(firm, time), occ, *always],
                          y='low_minimum', extra=('post_index',))
    low_same = estimate('Low quote: baseline on firm-quarter sample',
                        d.post_index.isin(low_firm_q['sample'].post_index), y='low_minimum')
    assert low_same['N'] == low_firm_q['N']
    estimate('Low quote: pre-expansion placebo, 2023Q1', eligible & d[time].lt(7),
             regressors=('placebo',), y='low_minimum')
    labels = ['Specification', 'Estimate', 'SE', 'CI low', 'CI high', 'p', 'N', 'Clusters']
    pd.DataFrame(rows, columns=labels).to_csv(root/'EL_minimum_identification.csv', index=False)

    sample = d.iloc[original['sample'].post_index]
    sample = sample.loc[sample[time].lt(7), [occ, 'exposure', outcome, 'highest_salary']].copy()
    sample['Quoted minimum (CNY)'] = np.expm1(sample[outcome].astype(float)).round(2)
    sample['Log quoted minimum'] = sample[outcome]
    sample['Minimum at or below CNY 8000'] = (sample['Quoted minimum (CNY)'] <= 8000).astype(float)
    sample['Log wage range'] = sample.highest_salary - sample[outcome]
    q1, q3 = d.iloc[original['sample'].post_index].groupby(occ).exposure.first().quantile([.25,.75])
    summaries = []
    for label, mask in [('All advertisements', sample.exposure.notna()),
                        ('Bottom exposure quartile', sample.exposure.le(q1)),
                        ('Top exposure quartile', sample.exposure.ge(q3))]:
        obs = sample.loc[mask]
        summaries.append((label, len(obs), obs[occ].nunique(), *obs[[
            'exposure', 'Quoted minimum (CNY)', 'Log quoted minimum',
            'Minimum at or below CNY 8000', 'Log wage range']].mean()))
    cols=['Sample','N','Occupations','Exposure','Quoted minimum (CNY)','Log quoted minimum',
          'Minimum at or below CNY 8000','Log wage range']
    pd.DataFrame(summaries,columns=cols).to_csv(root/'EL_minimum_pre_descriptives.csv',index=False)
