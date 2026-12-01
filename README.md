# Generative AI exposure and low wage quotes: Evidence from a Chinese recruitment platform

Replication materials for the Economics Letters submission.

## Reproduce the article

Use Python 3.11 or later. From the package directory:

```bash
python -m pip install -r requirements.txt
python replicate.py --el-minimum
```

The command writes the following files in `replication_output/el/`.

| Article item | Output |
| --- | --- |
| Table 2 and appendix Tables A2 and A10 | `EL_minimum_estimates.csv` |
| Table 3 and appendix Table A4 | `EL_pay_thresholds.csv` |
| Table 4 | `EL_minimum_estimates.csv` and `EL_minimum_identification.csv` and `EL_quote_components.csv` |
| Table 5 and appendix Table A8 | `EL_quote_components.csv` |
| Fig. 1 | `EL_event_panel_estimates.csv`, `EL_DID_Figure_1.pdf` and PNG |
| Fig. 2 | `EL_exposure_adjusted_series.csv`, `EL_Exposure_Adjusted_Figure_2.pdf` and PNG |
| Appendix Table A3 | `EL_minimum_event.csv`, `EL_minimum_event.pdf`, `EL_minimum_event.png` |
| Appendix Table A1 | `EL_minimum_sample_flow.csv` |
| Appendix Table A6 | `EL_minimum_identification.csv` |
| Appendix Table A7 | `EL_minimum_pre_descriptives.csv` |
| Exposure quantiles, pre-period median, and pre-period tests | `EL_minimum_diagnostics.csv` |

The contrast in the main text uses the 90th minus the 10th exposure percentiles across baseline advertisements. For log outcomes, the percent change is 100 times exp(contrast × coefficient) minus 100. For the threshold outcome, the change in percentage points is 100 times contrast × coefficient. For the yuan outcome the contrast is in yuan. Tests use occupation-class clusters. The output contains adjusted R² and small-sample t-based confidence intervals.

The identification checks can be run on their own with `python replicate.py --el-identification`. The false rollout date is 2023Q1 and its sample ends in 2023Q2. Firm-by-quarter comparisons use the same advertisements for each outcome. Summary statistics are calculated from the baseline estimation sample before public rollout.

## Data

The archive holds the prepared input tables. Its SHA-256 is `8aaa647181b373c6fb7dfa979fc48900b08aceea6845a2470d35e7fe2af2c91a`. See `Variable_Dictionary.md` and section 2 in the article. `lowest_salary` stores ln(1 + quoted monthly minimum), winsorized before transformation. The binary outcome compares monthly minima reconstructed to the nearest fen against the pre-expansion baseline-sample median. `id_class2` identifies occupation classes. Class exposure is fixed across quarters. `quarter_n` runs from 3 (2022Q3) through 11 (2024Q3). The full-time definition excludes any advertisement with a part-time flag. The post period starts in 2023Q3. The replication input contains prepared records, and the original advertisements are not included.

Use `python replicate.py --el-quotes` to reproduce the lower quote, upper quote, range, and low-quote results on identical ads within each model.

Run `python replicate.py --el-figures` to regenerate both figures, or `python replicate.py --el-adjusted-series` for Fig. 2 alone. Fig. 1 uses quarter-specific slopes. Fig. 2 subtracts each pooled Table A8 slope times the quarterly mean of (exposure minus its 10th percentile) × Post. Panel E shows the signed contributions from the two quotes and their net difference. Its 95% interval uses the standard error of the pooled log-range slope, conditional on the observed quarterly exposure means.

To re-render the Chinese charts from the CSV files, pass `--chinese-font /path/to/Chinese-font.otf` to `python event_panels.py replication_output/el` for Fig. 1 and to `python range_adjustment.py replication_output/el` for Fig. 2.
