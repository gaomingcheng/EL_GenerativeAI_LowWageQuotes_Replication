"""Estimates for the advertised minimum in the main Liepin vacancy sample."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f, t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from table_statistics import absorbed_rank, adjusted_r2


def run(frame, listed, fit, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data = frame.assign(minimum_yuan=np.expm1(frame.lowest_salary.astype(np.float64)))
    is_fulltime = data.part_time.isna() & data.quarter_n.between(3, 11)
    outcome = 'lowest_salary'
    treatment = ['treatmentq_ie']
    occ = 'id_class2'
    time_effects = [('city_id', 'quarter_n'), ('industry4n', 'quarter_n')]
    base_fe = ['id', occ, *time_effects]
    indexed = data.assign(source_index=np.arange(len(data), dtype=np.int64))
    rows = []

    def effect(label, table=indexed, y=outcome, x=treatment, fixed=base_fe, subset=is_fulltime, extras=()):
        r = fit(table, y, x, fixed, occ, subset, iterations=60, extra_cols=extras)
        b, se = float(r['beta'][0]), float(r['se'][0])
        g = r['sample'][occ].nunique()
        ci = t.ppf(.975, g-1) * se
        res = r['residualized'][:, 0] - b * r['residualized'][:, 1]
        fit_score = adjusted_r2(r['sample'][y], res, absorbed_rank(r['codes'])+1)
        rows.append([label, b, se, b-ci, b+ci, 2*t.sf(abs(b/se), g-1), r['N'], g, fit_score, float(r['sample'][y].mean())])
        return r

    main = effect('Log posted minimum', extras=['exposure', 'source_index'])
    eligible = indexed.iloc[main['sample'].source_index]
    quarters = pd.Index(range(3, 12), name='Quarter')
    flow = pd.DataFrame({
        'Prepared': indexed.loc[indexed.quarter_n.between(3, 11)].groupby('quarter_n').size(),
        'Full-time': indexed.loc[is_fulltime].groupby('quarter_n').size(),
        'Estimation': eligible.groupby('quarter_n').size(),
        'Occupation classes': eligible.groupby('quarter_n')[occ].nunique(),
    }).reindex(quarters)
    flow.index = [f'{2022 + (n - 1)//4}Q{(n - 1)%4 + 1}' for n in quarters]
    flow.to_csv(root/'EL_minimum_sample_flow.csv', index_label='Quarter')
    pre = eligible.loc[eligible.quarter_n.lt(7), 'minimum_yuan']
    assert len(pre)>0
    cutoff = round(pre.median(), 2)
    # Logs are stored as float32. Compare reconstructed CNY values at cent precision.
    frame_min = indexed.assign(at_or_below_pre_median=indexed.minimum_yuan.round(2).le(cutoff).astype(float))
    threshold = effect('At or below pre-period median', table=frame_min, y='at_or_below_pre_median')
    yuan = effect('Posted minimum in CNY', y='minimum_yuan')
    for cutoff_check in (6_000, 10_000, 12_000):
        extra_threshold = indexed.assign(cutoff_indicator=indexed.minimum_yuan.round(2).le(cutoff_check).astype(float))
        comparison = effect(f'Minimum <= CNY {cutoff_check}', table=extra_threshold, y='cutoff_indicator')
        assert comparison['N'] == main['N']
    assert main['N'] == threshold['N'] == yuan['N']
    effect('Exclude 2023Q3', subset=is_fulltime & data.quarter_n.ne(7))
    effect('Exclude 2024Q3', subset=is_fulltime & data.quarter_n.ne(11))
    q1, q3 = main['sample'].groupby(occ).exposure.first().quantile([.25, .75])
    at_top = data.exposure.ge(q3)
    quartile = indexed.assign(top_quartile_post=at_top.astype(float)*data.post2)
    effect('Highest vs lowest quartile', table=quartile, x=['top_quartile_post'],
           subset=is_fulltime & (data.exposure.le(q1) | at_top))
    pair = effect('Firm-by-occupation FE', fixed=[('id', occ), *time_effects], extras=['source_index'])
    same = effect('Separate FE on same pair sample', subset=indexed.source_index.isin(pair['sample'].source_index))
    assert same['N'] == pair['N']
    # Restrict to pairs observed on both sides in the eligible analysis file before
    # reapplying singleton removal, as in the alternative-sample estimates.
    match_cols = ['id', occ, 'city_id', 'industry4n', 'exposure', 'post2', *treatment]
    eligible_rows = indexed.loc[is_fulltime & indexed[match_cols].notna().all(axis=1)]
    both = eligible_rows.groupby(['id', occ]).post2.transform('nunique').eq(2)
    effect('Pairs observed before and after', subset=indexed.index.isin(eligible_rows.index[both]))
    for name, column in [('Routine cognitive', 'routine_cognitive'), ('Non-routine cognitive', 'nonroutine_cognitive')]:
        effect(name, subset=is_fulltime & data[column].eq(1))
    listed_data=listed.assign(posted_minimum=np.log1p(listed.lower_wage_level.astype(np.float64)))
    effect('Listed-firm ads', table=listed_data, y='posted_minimum',
           subset=listed.full_time.eq(1) & listed.quarter_n.between(3, 11))
    keys=['Specification', 'Estimate', 'SE', 'CI low', 'CI high', 'p', 'N', 'Clusters', 'Adjusted R2', 'Outcome mean']
    pd.DataFrame(rows, columns=keys).to_csv(root/'EL_minimum_estimates.csv', index=False)

    threshold_results = pd.DataFrame(rows, columns=keys).iloc[[3, 1, 4, 5]].copy()
    thresholds = [6_000, int(cutoff), 10_000, 12_000]
    threshold_results.insert(0, 'Threshold (CNY)', thresholds)
    threshold_results.insert(1, 'Pre-rollout share', [pre.round(2).le(c).mean() for c in thresholds])
    threshold_results.to_csv(root/'EL_pay_thresholds.csv', index=False)

    ev_x=['t2pre4', 't2pre3', 't2pre2', 't2current', 't2post1', 't2post2', 't2post3', 't2post4']
    e=fit(indexed, outcome, ev_x, base_fe, occ, is_fulltime, iterations=60)
    assert e['N']==main['N']
    g=e['sample'][occ].nunique()
    pre_b=e['beta'][:3]
    q=float(pre_b @ np.linalg.solve(e['vcov'][:3, :3], pre_b))/3
    p10, p90=main['sample'].exposure.quantile([.1, .9])
    e_data=pd.DataFrame({'Quarter':['2022Q3','2022Q4','2023Q1','2023Q3','2023Q4','2024Q1','2024Q2','2024Q3'],
                         'Coefficient':e['beta'], 'SE':e['se']})
    e_data=pd.concat([e_data.iloc[:3],pd.DataFrame({'Quarter':['2023Q2'],'Coefficient':[0.], 'SE':[0.]}),e_data.iloc[3:]],ignore_index=True)
    e_data['Scaled coefficient']=e_data.Coefficient*(p90-p10)
    e_data['Scaled CI low']=(e_data.Coefficient-t.ppf(.975,g-1)*e_data.SE)*(p90-p10)
    e_data['Scaled CI high']=(e_data.Coefficient+t.ppf(.975,g-1)*e_data.SE)*(p90-p10)
    e_data.to_csv(root/'EL_minimum_event.csv',index=False)
    pd.Series({'pretrend_F':q,'pretrend_p':f.sf(q,3,g-1),'p10':p10,'p90':p90,'exposure_spread':p90-p10,
               'cutoff_yuan':cutoff,'pre_threshold_share':(pre.round(2)<=cutoff).mean(),'pre_n':len(pre)}).to_csv(root/'EL_minimum_diagnostics.csv',header=['value'])

    fig,ax=plt.subplots(figsize=(7.2,3.05),layout='constrained')
    i=np.arange(len(e_data))
    ax.axvspan(3.5,8.5,color='#edf4f3')
    ax.axhline(0,color='#777777',lw=.8)
    ax.axvline(3.5,color='#777777',lw=.8,ls='--')
    ax.errorbar(i,e_data['Scaled coefficient'],yerr=t.ppf(.975,g-1)*e_data.SE*(p90-p10),
                fmt='o',color='#194a51',ms=4,capsize=3,lw=1.2)
    ax.set(xticks=i,xticklabels=e_data.Quarter,ylabel='Change in log posted minimum',xlim=(-.4,8.4))
    ax.tick_params(axis='x',labelsize=8)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(root/'EL_minimum_event.png',dpi=320)
    fig.savefig(root/'EL_minimum_event.pdf')
    plt.close(fig)
