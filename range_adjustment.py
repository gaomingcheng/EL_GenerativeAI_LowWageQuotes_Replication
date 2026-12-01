"""Figure 2: quarterly pay quotes adjusted to a common exposure benchmark."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import t


def run(postings, prepare, fit, root, coefficients=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    quarter = 'quarter_n'
    occupation = 'id_class2'
    treatment = ['treatmentq_ie']
    effects = ['id', occupation, ('city_id', quarter), ('industry4n', quarter)]
    lower, upper = 'lowest_salary', 'highest_salary'
    outcomes = {'floor': lower, 'ceiling': upper, 'range': 'log_range', 'low': 'low_quote'}
    mask = postings.part_time.isna() & postings[quarter].between(3, 11)
    mask &= postings[[lower, upper]].notna().all(axis=1)
    floor = postings[lower].astype(float)
    data = postings.assign(
        log_range=postings[upper].astype(float) - floor,
        low_quote=np.expm1(floor).round(2).le(8_000).astype(float),
    )
    sample, _ = prepare(data, outcomes.values(), treatment, effects, occupation, mask,
                        extra_cols=['exposure'])
    reference = sample.exposure.quantile(.10)

    if coefficients is None:
        estimates = {
            key: fit(data, column, treatment, effects, occupation, mask, iterations=60)
            for key, column in outcomes.items()
        }
        assert all(result['N'] == len(sample) for result in estimates.values())
        beta = {key: float(result['beta'][0]) for key, result in estimates.items()}
        range_se = float(estimates['range']['se'][0])
    else:
        beta = {key: float(coefficients.loc[label, 'Estimate'])
                for key, label in zip(outcomes, ('Log minimum', 'Log maximum', 'Log gap', 'Low quote'))}
        range_se = float(coefficients.loc['Log gap', 'SE'])
        assert coefficients.N.eq(len(sample)).all()

    np.testing.assert_allclose(beta['range'], beta['ceiling'] - beta['floor'], atol=1e-9)
    centered_exposure = np.where(sample[quarter].ge(7), sample.exposure - reference, 0.)
    aggregands = sample[[quarter, *outcomes.values()]].rename(
        columns={column: f'observed_{key}' for key, column in outcomes.items()}
    )
    aggregands = aggregands.astype({f'observed_{key}': 'float64' for key in outcomes})
    aggregands['centered_exposure_post'] = centered_exposure
    means = aggregands.groupby(quarter).mean()
    means['advertisements'] = aggregands.groupby(quarter).size()
    means['reference_exposure'] = reference
    dose = means.centered_exposure_post
    for key, slope in beta.items():
        means[f'{key}_coefficient'] = slope
        means[f'adjusted_{key}'] = means[f'observed_{key}'] - slope * dose
    means['floor_contribution'] = -beta['floor'] * dose
    means['ceiling_contribution'] = beta['ceiling'] * dose
    means['net_contribution'] = beta['range'] * dose
    margin = t.ppf(.975, sample[occupation].nunique() - 1) * range_se * dose.abs()
    means['net_CI_low'] = means.net_contribution - margin
    means['net_CI_high'] = means.net_contribution + margin

    np.testing.assert_allclose(means.adjusted_ceiling - means.adjusted_floor,
                               means.adjusted_range, atol=1e-9)
    np.testing.assert_allclose(means.floor_contribution + means.ceiling_contribution,
                               means.observed_range - means.adjusted_range, atol=1e-9)
    means.index = [f'{2022 + (n - 1) // 4}Q{(n - 1) % 4 + 1}' for n in means.index.astype(int)]
    means.index.name = 'Quarter'
    means.to_csv(root / 'EL_exposure_adjusted_series.csv')
    render(means, root)


def render(means, root, chinese_font=None):
    zh = chinese_font is not None

    def label(en, cn):
        return cn if zh else en

    if zh:
        font_manager.fontManager.addfont(chinese_font)
    family = font_manager.FontProperties(fname=chinese_font).get_name() if zh else 'DejaVu Sans'
    navy, rust, teal, charcoal = '#145175', '#a64d24', '#177973', '#293745'
    event, grid = '#69828f', '#d9e2e6'
    settings = {
        'font.family': family, 'font.size': 8.5, 'axes.titlesize': 9.4, 'axes.labelsize': 8.0,
        'xtick.labelsize': 7.0, 'ytick.labelsize': 7.7, 'axes.linewidth': .63,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False,
        'text.color': '#172a35', 'axes.labelcolor': '#172a35', 'xtick.color': '#2a3b47',
        'ytick.color': '#2a3b47', 'pdf.fonttype': 3 if zh else 42, 'ps.fonttype': 3 if zh else 42,
    }
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(7.10, 6.04))
        spec = fig.add_gridspec(3, 2, left=.105, right=.985, top=.88, bottom=.085,
                               height_ratios=(1.06, 1, 1.16), hspace=.55, wspace=.34)
        axes = [fig.add_subplot(spec[0, :])]
        axes += [fig.add_subplot(spec[i, j]) for i in (1, 2) for j in (0, 1)]
        x = np.arange(len(means))
        boundary = means.index.get_loc('2023Q3') - .5
        post = x > boundary
        for ax in axes:
            ax.set_xlim(-.30, len(x) - .70)
            ax.axvspan(boundary, len(x) - .70, color='#edf3f5', lw=0, zorder=0)
            ax.axvline(boundary, color=event, ls=(0, (3, 3)), lw=.85, zorder=2)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color=grid, lw=.60)
            ax.spines[['bottom', 'left']].set_color('#768894')
            ax.tick_params(length=2.5, pad=3)
            ax.set_xticks(x, [q[2:] for q in means.index])

        comparison_panels = [
            ('low', label('A. Posted minima at or below CNY 8,000', 'A. 工资下限不超过8,000元'),
             label('Share of ads (%)', '广告占比（%）'), 100, '%.0f'),
            ('floor', label('B. Posted minimum', 'B. 工资下限'),
             label('Mean log wage', '平均对数工资'), 1, '%.2f'),
            ('ceiling', label('C. Posted maximum', 'C. 工资上限'),
             label('Mean log wage', '平均对数工资'), 1, '%.2f'),
            ('range', label('D. Posted log range', 'D. 对数工资区间'),
             label('Mean log range', '平均对数区间'), 1, '%.3f'),
        ]
        for ax, (key, title, units, scale, fmt) in zip(axes, comparison_panels):
            observed, adjusted = (scale * means[f'{series}_{key}'] for series in ('observed', 'adjusted'))
            ax.set_title(title, loc='left', fontweight='semibold', pad=6)
            ax.set_ylabel(units)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
            ax.fill_between(x, observed, adjusted, where=post, color='#c7d9e4', alpha=.66, lw=0)
            ax.plot(x, observed, color=navy, marker='o', ms=3.1, lw=1.45, zorder=3)
            ax.plot(x, adjusted, color=rust, marker='s', ms=3.8, lw=1.3,
                    markevery=np.flatnonzero(post).tolist(), ls=(0, (4, 2)), mfc='white', zorder=4)
            ax.margins(y=.16)
        # Equal vertical tick spacing makes the movement of the endpoints comparable.
        axes[1].set_ylim(8.98, 9.43)
        axes[2].set_ylim(9.47, 9.92)
        for ax, start in [(axes[1], 9.0), (axes[2], 9.49)]:
            ax.set_yticks(start + .1 * np.arange(5))

        ax = axes[4]
        ax.set_title(label('E. Fitted contributions to the range', 'E. 两端报价对区间的拟合贡献'),
                     loc='left', fontweight='semibold', pad=6)
        ax.set_ylabel(label('Log points', '对数点'))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
        ax.axhline(0, color=event, lw=.8, zorder=1)
        ax.fill_between(x[post], means.net_CI_low[post], means.net_CI_high[post],
                        color='#adbed0', alpha=.70, lw=0, zorder=2)
        for key, color, marker, style in [
            ('floor_contribution', teal, '^', (0, (4, 2))),
            ('ceiling_contribution', rust, 'v', (0, (1, 2))),
            ('net_contribution', charcoal, 'o', '-'),
        ]:
            ax.plot(x, means[key], color=color, lw=1.35, ls=style, marker=marker,
                    ms=3.1, markevery=np.flatnonzero(post).tolist(), zorder=3)
        ax.margins(y=.18)
        for ax in axes[3:]:
            ax.set_xlabel(label('Quarter', '季度'), labelpad=4)
        fig.legend(handles=[
            Line2D([], [], color=navy, marker='o', lw=1.45, ms=3.1,
                   label=label('Observed', '观察值')),
            Line2D([], [], color=rust, marker='s', ls=(0, (4, 2)), lw=1.3, ms=3.8, mfc='white',
                   label=label('Adjusted to 10th exposure percentile', '按暴露度第10分位调整')),
            Patch(facecolor='#edf3f5', label=label('Public rollout period', '公众开放期')),
        ], loc='upper center', bbox_to_anchor=(.53, .997), frameon=False, ncol=3, columnspacing=1.6)
        fig.legend(handles=[
            Line2D([], [], color=teal, marker='^', ls=(0, (4, 2)), lw=1.35, ms=3.1,
                   label=label('Minimum', '下限贡献')),
            Line2D([], [], color=rust, marker='v', ls=(0, (1, 2)), lw=1.35, ms=3.1,
                   label=label('Maximum', '上限贡献')),
            Line2D([], [], color=charcoal, marker='o', lw=1.35, ms=3.1,
                   label=label('Net', '净贡献')),
            Patch(facecolor='#adbed0', alpha=.70, label=label('Net 95% CI', '净贡献95%区间')),
        ], loc='lower right', bbox_to_anchor=(1., -.005), frameon=False, ncol=4,
                   fontsize=7.2, columnspacing=.8, handlelength=1.55)
        suffix = '_ZH' if zh else ''
        stem = Path(root) / f'EL_Exposure_Adjusted_Figure_2{suffix}'
        fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.06)
        fig.savefig(stem.with_suffix('.png'), dpi=420, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render Figure 2 from its quarterly series.')
    parser.add_argument('root', type=Path)
    parser.add_argument('--chinese-font', type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.root / 'EL_exposure_adjusted_series.csv', index_col='Quarter')
    render(data, args.root, args.chinese_font)
