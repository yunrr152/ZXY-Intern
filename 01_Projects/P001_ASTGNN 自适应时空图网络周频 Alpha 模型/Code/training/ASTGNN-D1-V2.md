# ASTGNN 实验方案

每次加载一份基线与一份实验覆盖。短跑覆盖 `local_smoke.yaml` 只把轮次改为 1。固定 30 日窗口、GRU 64 维、64 个因子及种子 3407。本轮使用本地单卡。
本地单年测试中，前向填充的 RankIC 显著高于零填充，因此修改共同**基线方案使用前向填充**，01 方案单独保留零填充作为对照。
30日窗口要求首日完整，累计缺失最多6日。
LightGBM 单独重拟合时使用前向填充基线新导出的冻结因子。

**希望先运行lgb相关的参数方案和astgnn的修改目标损失函数的方案，**

| 编号  | 覆盖文件                                                                                  | 实验设置                                                                                                 |
| --- | ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 01  | [window_zero_fill](configs/experiments/window_zero_fill.yaml)                         | 在标准化后填零，与前向填充基线对照。两组使用相同的窗口筛选规则。                                                                     |
| 02  | [prediction_ic](configs/experiments/prediction_ic.yaml)                               | ASTGNN 用每日截面 Pearson 负 IC 作为预测损失，并按验证 IC 选轮。LightGBM 沿用基线回归。                                         |
| 03  | [prediction_ic_lgb_lambdarank](configs/experiments/prediction_ic_lgb_lambdarank.yaml) | ASTGNN 用截面 IC 训练和选轮，LightGBM 用新提取的因子做 LambdaRank，沿用默认 NDCG@50 选轮。                                    |
| 04  | [lgb_huber](configs/experiments/lgb_huber.yaml)                                       | 使用连续收益标签，按验证 Huber 损失选轮次。                                                                            |
| 05  | [lgb_lambdarank](configs/experiments/lgb_lambdarank.yaml)                             | 每个交易日一个排序组，组内收益分为 5 档，按验证 NDCG@50 选轮。                                                                |
| 06  | [lgb_lambdarank_10bins](configs/experiments/lgb_lambdarank_10bins.yaml)               | 每个交易日一个排序组，组内收益分为 10 档，按验证 NDCG@50 选轮。                                                               |
| 07  | [lgb_leaf_20](configs/experiments/lgb_leaf_20.yaml)                                   | 将叶子最小样本数设为 20。20 与 LightGBM 默认值一致时可复用基线。                                                             |
| 08  | [lgb_leaf_100](configs/experiments/lgb_leaf_100.yaml)                                 | 将叶子最小样本数设为 100。20 与 LightGBM 默认值一致时可复用基线。                                                            |
| 09  | [lgb_leaf_300](configs/experiments/lgb_leaf_300.yaml)                                 | 将叶子最小样本数设为 300。20 与 LightGBM 默认值一致时可复用基线。                                                            |
| 10  | [lgb_lookback_1](configs/experiments/lgb_lookback_1.yaml)                             | 最后运行。使用最近 1 年训练因子，共用验证和预测数据。                                                                         |
| 11  | [lgb_lookback_2](configs/experiments/lgb_lookback_2.yaml)                             | 最后运行。使用最近 2 年训练因子，共用验证和预测数据。                                                                         |
| 12  | [lgb_lookback_3](configs/experiments/lgb_lookback_3.yaml)                             | 最后运行。使用最近 3 年训练因子，共用验证和预测数据。                                                                         |
| 13  | [orth_0005](configs/experiments/orth_0005.yaml)                                       | 降低正交约束，比较因子相关性、有效秩和样本外排序。                                                                            |
| 14  | [orth_005](configs/experiments/orth_005.yaml)                                         | 加强正交约束，比较因子相关性、有效秩和样本外排序。                                                                            |
| 15  | [ifgsm_1](configs/experiments/ifgsm_1.yaml)                                           | 比较一次对抗扰动迭代。                                                                                          |
| 16  | [ifgsm_2](configs/experiments/ifgsm_2.yaml)                                           | 比较两次对抗扰动迭代。                                                                                          |
| 17  | [graph_embed_8](configs/experiments/graph_embed_8.yaml)                               | 比较较小的 TGC 股票嵌入。                                                                                      |
| 18  | [graph_embed_32](configs/experiments/graph_embed_32.yaml)                             | 比较较大的 TGC 股票嵌入。                                                                                      |
| 19  | [lr_0003](configs/experiments/lr_0003.yaml)                                           | 比较较小的 AdamW 学习率。                                                                                     |
| 20  | [lr_003](configs/experiments/lr_003.yaml)                                             | 比较较大的 AdamW 学习率。                                                                                     |
| 21  | [window_relative_to_end](configs/experiments/window_relative_to_end.yaml)             | 对原始 30 日窗口做 T 日相对量纲调整，每只股票的高、开、低、收和 VWAP 除以该股票 T 日收盘价，成交量除以该股票 T 日成交量。保留前向填充，重新训练 ASTGNN 和 LightGBM。 |


以下是本地单次跑通流程生成的结果，仅供参考

| 方案                                |  Pearson IC |      RankIC |  RankICIR |
| --------------------------------- | ----------: | ----------: | --------: |
| 15 `ifgsm_1`                      | **0.05814** |     0.05961 |     0.542 |
| 18 `graph_embed_32`               |     0.05487 | **0.06006** | **0.576** |
| 基线                                |     0.05755 |     0.05830 |     0.539 |
| 04 `lgb_huber`                    |     0.05755 |     0.05830 |     0.539 |
| 08 `lgb_leaf_100`                 |     0.05792 |     0.05827 |     0.540 |
| 01 `window_zero_fill`             |     0.04412 |     0.05380 |     0.480 |
| 13 `orth_0005`                    |     0.05162 |     0.05049 |     0.471 |
| 19 `lr_0003`                      |     0.04247 |     0.04291 |     0.409 |
| 12 `lgb_lookback_3`               |     0.02566 |     0.02091 |     0.235 |
| 06 `lgb_lambdarank_10bins`        |    −0.00457 |     0.00087 |     0.012 |
| 21 `window_relative_to_end`       |     0.00021 |     0.00398 |     0.051 |
| 02 `prediction_ic`                |    −0.01483 |    −0.02800 |    −0.439 |
| 03 `prediction_ic_lgb_lambdarank` |    −0.00524 |    −0.00551 |    −0.088 |

## 单卡跑一个预测年、一轮

在 `Code` 目录启动 PowerShell。示例使用现有的日面板 Parquet 路径，可按本机数据调整。2018 需有 10 个训练日历年和一个验证年覆盖，可按输入数据改为合适预测年。

```powershell
conda activate astgnn
$panel = 'dataset/output/day_panel_2006_2026_labeled.parquet'
$year = 2018
python -m training.train --config training/configs/baseline_local.yaml `
  --override training/configs/local_smoke.yaml --data $panel `
  --first-prediction-year $year --last-prediction-year $year `
  --output outputs/smoke_baseline/predictions.csv `
  --checkpoint-dir outputs/smoke_baseline/checkpoints `
  --factor-dir outputs/smoke_baseline/factors --export-lookback-years 3
```

这条命令完成一整轮，再拟合 LightGBM 并输出一个预测年。若要测试 ASTGNN 参数，在 `local_smoke.yaml` 后再加一份对应的实验覆盖，把命令中的输出、checkpoint 和因子目录改为该实验独立的路径。重复运行请使用新目录。去掉单轮覆盖即可沿用基线 20 轮。

## 复用冻结因子拟合 LightGBM

```powershell
python -m training.refit_lightgbm `
  --override training/configs/experiments/lgb_lambdarank.yaml `
  --factor-file "outputs/smoke_baseline/factors/factors_$year.pt" `
  --output outputs/smoke_lambdarank/predictions.csv
```

重新拟合从因子包加载该次运行的基线模型配置，再应用本组 LightGBM 覆盖。LambdaRank 每个交易日一个排序组，同日收益相同的股票使用相同等级。`lightgbm.relevance_bins` 控制组内分档数，5 档的标签是 0–4，10 档的标签是 0–9。两组均按验证 NDCG@50 选轮，可用同一份冻结因子比较样本外 Q1 和空头超额。Huber 使用连续收益标签及验证 Huber 损失。回看年数最后跑，从同一份冻结因子包按日期截取 1、2、3 年，共用验证和预测段。导出 3 年因子时，基线树仍只拟合最近 1 年。

每个预测输出旁保存生效配置。树模型重新拟合的快照另外记录选轮次的指标、值和最佳轮次。正式比较使用逐年 RankIC、RankICIR 和头部组合收益。

## 服务器四卡六种子
本地单卡仍使用上面的 training.train 和 local_smoke.yaml。服务器从 Code 目录运行 training.ensemble，每个输出目录对应一个方案。种子示例需换成六个不同的指定值。

```bash
python -m training.ensemble \
  --config training/configs/server_six_seeds.yaml \
  --override training/configs/experiments/prediction_ic.yaml \
  --data dataset/output/day_panel_2006_2026_labeled.parquet \
  --first-prediction-year 2018 --last-prediction-year 2018 \
  --seeds 0 47 3407 1 2 1234 \
  --output-dir outputs/server_prediction_ic
```

省略 --override 可跑基线。默认训练 20 轮。六个种子按输入顺序绑定逻辑卡 0、1、2、3、0、1，同时启动六个进程。用 CUDA_VISIBLE_DEVICES 选择物理卡，逻辑卡 0 和 1 各需容纳两个训练进程。

predict0.parquet 至 predict5.parquet 对应种子输入顺序。最终 predict.parquet 按日期、股票、验证年和预测年对齐，对六个 LightGBM 最终分数 C 取算术平均。逐种子日志、生效配置和检查点也在输出目录下。原命令加 --resume 可恢复中断的同一个运行。
