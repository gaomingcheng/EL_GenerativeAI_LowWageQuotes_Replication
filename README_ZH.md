# 生成式人工智能暴露与低工资报价：来自中国招聘平台的证据

Economics Letters 投稿稿件的复现文件。请在复现包目录下以 Python 3.11 或更高版本运行。

```bash
python -m pip install -r requirements.txt
python replicate.py --el-minimum
```

结果写入 `replication_output/el/`。

| 稿件项目 | 输出文件 |
| --- | --- |
| 正文表2和附表A2、A10 | `EL_minimum_estimates.csv` |
| 正文表3和附表A4 | `EL_pay_thresholds.csv` |
| 正文表4 | `EL_minimum_estimates.csv`、`EL_minimum_identification.csv`、`EL_quote_components.csv` |
| 正文表5和附表A8 | `EL_quote_components.csv` |
| 正文图1 | `EL_event_panel_estimates.csv`、`EL_DID_Figure_1.pdf`及PNG图件 |
| 正文图2 | `EL_exposure_adjusted_series.csv`、`EL_Exposure_Adjusted_Figure_2.pdf`及PNG图件 |
| 附表A3 | `EL_minimum_event.csv` |
| 附表A1 | `EL_minimum_sample_flow.csv` |
| 附表A6 | `EL_minimum_identification.csv` |
| 附表A7 | `EL_minimum_pre_descriptives.csv` |
| 暴露度分位数、事前中位数和事前联合检验 | `EL_minimum_diagnostics.csv` |

按基准招聘广告计算暴露度第90和第10分位之差。对数模型按 100 ×［exp（分位差 × 系数）−1］换算百分比。门槛指标将分位差乘系数再乘100，得到百分点。人民币模型直接以元表示。标准误按职业类别聚类。

整理后的数据表和变量说明见复现包。`lowest_salary` 存储 ln（1＋缩尾后的月工资报价下限），按分还原后与事前基准样本中位数比较。`id_class2` 标识职业类别，职业暴露度在时间上固定。`quarter_n` 取值3至11，对应2022年第三季度至2024年第三季度。全职样本排除标记为兼职的广告，从2023年第三季度起定义为事后期。

`python replicate.py --el-identification` 可单独复现识别检验和事前描述统计。虚拟开放设为2023年第一季度，估计只使用开放前季度。企业×季度模型在各结果对应的共同广告样本中与基准模型比较。

运行 `python replicate.py --el-quotes`，可在各模型内使用同一批广告复现上下限、区间和低报价的估计。

运行 `python replicate.py --el-figures` 可以重估并绘制两张图。`python replicate.py --el-adjusted-series` 单独绘制图2。图1使用季度交互项。图2用附表A8的合并估计系数乘以（暴露度减去其第10分位）×事后期的季度均值，再从各结果的观察均值中扣除。面板E列出两个端点的贡献、净贡献，以及按区间系数的职业聚类标准误计算的逐点95%置信区间。

从CSV文件重绘中文图件时，在 `python event_panels.py replication_output/el`（图1）或 `python range_adjustment.py replication_output/el`（图2）后添加 `--chinese-font /path/to/Chinese-font.otf`。
