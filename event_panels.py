"""Publication panels for the exposure-by-quarter models."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd
from scipy.stats import f, t

QUARTERS = dict(zip(range(3,12), ['2022Q3','2022Q4','2023Q1','2023Q2','2023Q3',
                                   '2023Q4','2024Q1','2024Q2','2024Q3']))
OUTCOMES = [
    ('minimum', 'Log minimum', '(a) Posted wage floor', '(a) 工资报价下限', 'Log points', '对数点'),
    ('maximum', 'Log maximum', '(b) Posted wage ceiling', '(b) 工资报价上限', 'Log points', '对数点'),
    ('range', 'Log range', '(c) Posted wage range', '(c) 工资报价区间', 'Log points', '对数点'),
    ('low', 'Low quote', '(d) Wage floor ≤ CNY 8,000', '(d) 工资下限不超过8,000元', 'Percentage points', '百分点'),
]

def run(postings, fit, root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    occ, time='id_class2','quarter_n'
    always=[('city_id',time),('industry4n',time)]
    base=['id',occ,*always]
    l,u='lowest_salary','highest_salary'
    index='event_row'
    low=postings[l].astype(float)
    p=postings.assign(event_row=np.arange(len(postings)),
                      log_range=postings[u].astype(float)-low,
                      low_quote=np.where(low.notna(), np.expm1(low).round(2).le(8000),np.nan))
    full=p.part_time.isna() & p[time].between(3,11) & p[[l,u]].notna().all(axis=1)
    main_q=[3,4,5,7,8,9,10,11]
    ev_cols=['t2pre4','t2pre3','t2pre2','t2current','t2post1','t2post2','t2post3','t2post4']

    def regression(y, mask, fixed=base, x=ev_cols, extra=()):
        return fit(p,y,x,fixed,occ,mask,iterations=60,extra_cols=[index,*extra])

    first=regression(l,full,extra=['exposure'])
    ids=first['sample'][index].to_numpy()
    p10,p90=first['sample'].exposure.quantile([.10,.90])
    gap=p90-p10
    rows=[]
    def record(fig, panel, series, result, quarters=main_q, ref=6, post=7, probability=False):
        g=result['sample'][occ].nunique()
        k=len(quarters)
        beta=result['beta'][:k]
        se=result['se'][:k]
        # Test only the coefficients dated strictly before the public rollout.
        pre=[i for i,q in enumerate(quarters) if q<post]
        cov=result['vcov'][np.ix_(pre,pre)]
        score=float(beta[pre] @ np.linalg.solve(cov,beta[pre])/len(pre))
        pre_p=f.sf(score,len(pre),g-1)
        scale=gap*(100 if probability else 1)
        critical=t.ppf(.975,g-1)
        for j,q in enumerate(quarters):
            b,s=beta[j],se[j]
            rows.append((fig,panel,series,QUARTERS[q],q-post,False,b,s,scale*b,
                         scale*(b-critical*s),scale*(b+critical*s),result['N'],g,pre_p,p10,p90))
        rows.append((fig,panel,series,QUARTERS[ref],ref-post,True,0.,np.nan,0.,
                     np.nan,np.nan,result['N'],g,pre_p,p10,p90))

    record(1,'minimum','Baseline',first)
    for key,field in [('maximum',u),('range','log_range'),('low','low_quote')]:
        r=regression(field,full)
        np.testing.assert_array_equal(r['sample'][index].to_numpy(),ids)
        record(1,key,'Baseline',r,probability=key=='low')

    cols=['Figure','Panel','Series','Quarter','Event time','Reference','Coefficient','SE',
          'Estimate','CI low','CI high','Advertisements','Clusters','Pretrend p','Exposure p10','Exposure p90']
    result=pd.DataFrame(rows,columns=cols).sort_values(['Figure','Panel','Series','Event time'])
    result.to_csv(root/'EL_event_panel_estimates.csv',index=False)
    render(result,root)


def render(result,root,chinese=False,font=None):
    root=Path(root)
    plt.rcParams.update({
        'font.family':font_manager.FontProperties(fname=font).get_name() if font else 'DejaVu Sans',
        'font.size':9, 'axes.labelsize':8.5, 'axes.titlesize':9, 'xtick.labelsize':8,
        'ytick.labelsize':8, 'axes.linewidth':.65, 'axes.unicode_minus':False,
        'pdf.fonttype':42, 'ps.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False,
        'figure.facecolor':'white', 'savefig.facecolor':'white',
        'text.color':'#12212b','axes.labelcolor':'#12212b','xtick.color':'#223440','ytick.color':'#223440'
    })
    if font:font_manager.fontManager.addfont(font)
    navy,muted='#124864','#58666f'
    suffix='_ZH' if chinese else ''
    y_log='对数点' if chinese else 'Log points'
    x_main='距公开开放的季度数' if chinese else 'Quarters from public rollout'
    figure, panels = 1, OUTCOMES
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.05),layout='constrained')
    fig.get_layout_engine().set(w_pad=.09,h_pad=.09,wspace=.075,hspace=.09)
    limits={}
    for p in panels:
        r=result[(result.Figure==figure) & (result.Panel==p[0])]
        values=r[['CI low','CI high']].to_numpy().ravel()
        limits[p[0]]=(min(0,np.nanmin(values)),max(0,np.nanmax(values)))
    common_keys=([p[0] for p in panels[:3]])
    low=min(limits[k][0] for k in common_keys)
    high=max(limits[k][1] for k in common_keys)
    for i,(ax,panel) in enumerate(zip(axes.flat,panels,strict=True)):
        key=panel[0]
        r=result[(result.Figure==figure)&(result.Panel==key)]
        ax.set_title(panel[3 if chinese else 2],
                     loc='left',fontweight='semibold',pad=8)
        ax.set_ylabel(('百分点' if chinese else 'Percentage points') if key=='low' else y_log)
        if i>=2:
            ax.set_xlabel(x_main)
        ticks=np.arange(-4,5)
        ax.set_xlim(ticks[0]-.40,ticks[-1]+.40)
        ax.set_xticks(ticks)
        ax.set_axisbelow(True)
        ax.axhline(0,color='#53626a',linewidth=.82,zorder=1)
        ax.axvline(-.5,color='#718b99',linestyle=(0,(4,3)),linewidth=.9,zorder=1)
        ax.grid(axis='y',color='#dfe5e9',linewidth=.6,zorder=0)
        ax.spines[['left','bottom']].set_color('#72808b')
        ax.tick_params(length=3,pad=3)
        bottom,top=(low,high) if key in common_keys else limits[key]
        pad=(top-bottom)*.105
        ax.set_ylim(bottom-pad,top+pad)
        if key=='low':
            ax.yaxis.set_major_locator(ticker.MaxNLocator(5,integer=True))
            ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:.0f}'))
        else:
            ax.yaxis.set_major_locator(ticker.MultipleLocator(.02))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        data=r.sort_values('Event time')
        selected=data[~data.Reference]
        e=selected.Estimate
        ax.errorbar(selected['Event time'],e,yerr=[e-selected['CI low'],selected['CI high']-e],
                    color=navy,linewidth=1.05,elinewidth=.95,
                    capsize=2.2,capthick=.9,marker='o',markersize=3.7,
                    ls='none',zorder=3)
        ax.plot(data['Event time'],data.Estimate,color=navy,linewidth=1.02,linestyle='-',zorder=2)
        ref=r.loc[r.Reference,'Event time'].iloc[0]
        ax.scatter([ref],[0],s=27,marker='o',facecolor='white',edgecolor=muted,
                   linewidth=.9,zorder=5)
    name=f'EL_DID_Figure_{figure}{suffix}'
    fig.savefig(root/f'{name}.pdf',bbox_inches='tight',pad_inches=.085)
    fig.savefig(root/f'{name}.png',dpi=420,bbox_inches='tight',pad_inches=.085)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Render figure PDFs and PNGs from the released coefficient CSV.')
    ap.add_argument('root',type=Path)
    ap.add_argument('--chinese-font',type=Path,help='Path to a Chinese font (TTF or OTF).')
    opt=ap.parse_args()
    render(pd.read_csv(opt.root/'EL_event_panel_estimates.csv'),opt.root,bool(opt.chinese_font),opt.chinese_font)
