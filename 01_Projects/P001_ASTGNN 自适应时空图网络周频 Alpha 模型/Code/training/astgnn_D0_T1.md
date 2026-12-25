# ASTGNN 实验方案

每次加载一份基线与一份实验覆盖。短跑覆盖 `local_smoke.json` 只把轮次改为 1。固定 30 日窗口、GRU 64 维、64 个因子及种子 3407。本轮使用本地单卡。
本地单年测试中，前向填充的 RankIC 显著高于零填充，因此修改共同**基线方案使用前向填充**，01 方案单独保留零填充作为对照。
30日窗口要求首日完整，累计缺失最多6日。
LightGBM 单独重拟合时使用前向填充基线新导出的冻结因子。

**希望先运行lgb相关的参数方案和astgnn的修改目标损失函数的方案，**

| 编号  | 覆盖文件                                                                                  | 实验设置                                                                                                 |
| --- | ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 01  | [window_zero_fill](../configs/training/astgnn/astgnn1_D0_T1/overrides/window_zero_fill.json)                         | 在标准化后填零，与前向填充基线对照。两组使用相同的窗口筛选规则。                                                                     |
| 02  | [prediction_ic](../configs/training/astgnn/astgnn1_D0_T1/overrides/prediction_ic.json)                               | ASTGNN 用每日截面 Pearson 负 IC 作为预测损失，并按验证 IC 选轮。LightGBM 沿用基线回归。                                         |
| 03  | [prediction_ic_lgb_lambdarank](../configs/training/astgnn/astgnn1_D0_T1/overrides/prediction_ic_lgb_lambdarank.json) | ASTGNN 用截面 IC 训练和选轮，LightGBM 用新提取的因子做 LambdaRank，沿用默认 NDCG@50 选轮。                                    |
| 04  | [lgb_huber](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_huber.json)                                       | 使用连续收益标签，按验证 Huber 损失选轮次。                                                                            |
| 05  | [lgb_lambdarank](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_lambdarank.json)                             | 每个交易日一个排序组，组内收益分为 5 档，按验证 NDCG@50 选轮。                                                                |
| 06  | [lgb_lambdarank_10bins](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_lambdarank_10bins.json)               | 每个交易日一个排序组，组内收益分为 10 档，按验证 NDCG@50 选轮。                                                               |
| 07  | [lgb_leaf_20](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_leaf_20.json)                                   | 将叶子最小样本数设为 20。20 与 LightGBM 默认值一致时可复用基线。                                                             |
| 08  | [lgb_leaf_100](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_leaf_100.json)                                 | 将叶子最小样本数设为 100。20 与 LightGBM 默认值一致时可复用基线。                                                            |
| 09  | [lgb_leaf_300](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_leaf_300.json)                                 | 将叶子最小样本数设为 300。20 与 LightGBM 默认值一致时可复用基线。                                                            |
| 10  | [lgb_lookback_1](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_lookback_1.json)                             | 最后运行。使用最近 1 年训练因子，共用验证和预测数据。                                                                         |
| 11  | [lgb_lookback_2](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_lookback_2.json)                             | 最后运行。使用最近 2 年训练因子，共用验证和预测数据。                                                                         |
| 12  | [lgb_lookback_3](../configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_lookback_3.json)                             | 最后运行。使用最近 3 年训练因子，共用验证和预测数据。                                                                         |
| 13  | [orth_0005](../configs/training/astgnn/astgnn1_D0_T1/overrides/orth_0005.json)                                       | 降低正交约束，比较因子相关性、有效秩和样本外排序。                                                                            |
| 14  | [orth_005](../configs/training/astgnn/astgnn1_D0_T1/overrides/orth_005.json)                                         | 加强正交约束，比较因子相关性、有效秩和样本外排序。                                                                            |
| 15  | [ifgsm_1](../configs/training/astgnn/astgnn1_D0_T1/overrides/ifgsm_1.json)                                           | 比较一次对抗扰动迭代。                                                                                          |
| 16  | [ifgsm_2](../configs/training/astgnn/astgnn1_D0_T1/overrides/ifgsm_2.json)                                           | 比较两次对抗扰动迭代。                                                                                          |
| 17  | [graph_embed_8](../configs/training/astgnn/astgnn1_D0_T1/overrides/graph_embed_8.json)                               | 比较较小的 TGC 股票嵌入。                                                                                      |
| 18  | [graph_embed_32](../configs/training/astgnn/astgnn1_D0_T1/overrides/graph_embed_32.json)                             | 比较较大的 TGC 股票嵌入。                                                                                      |
| 19  | [lr_0003](../configs/training/astgnn/astgnn1_D0_T1/overrides/lr_0003.json)                                           | 比较较小的 AdamW 学习率。                                                                                     |
| 20  | [lr_003](../configs/training/astgnn/astgnn1_D0_T1/overrides/lr_003.json)                                             | 比较较大的 AdamW 学习率。                                                                                     |
| 21  | [window_relative_to_end](../configs/training/astgnn/astgnn1_D0_T1/overrides/window_relative_to_end.json)             | 对原始 30 日窗口做 T 日相对量纲调整，每只股票的高、开、低、收和 VWAP 除以该股票 T 日收盘价，成交量除以该股票 T 日成交量。保留前向填充，重新训练 ASTGNN 和 LightGBM。 |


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

在 `Code` 目录启动 PowerShell。T1 配置采用 12 月 14 日的前向填充基线，预测 2018 年，训练一轮 ASTGNN，LightGBM 提升三轮。常规对照可用 `run.py all`，程序会准备或复用 D1 的逐日样本和切分。

```powershell
conda activate astgnn
$batch = Get-Date -Format yyyyMMdd_HHmmss
$t1Run = "results/astgnn/astgnn1_D1_T1/$batch"

python -B run.py all --config configs/training/astgnn/baseline_local.json `
  --output $t1Run --log-dir "logs/training/astgnn/astgnn1_D1_T1/$batch"

python -B run.py replay --output $t1Run
```

例如，执行 T3 方案 02 时，在同一基线之上指定 `prediction_ic.json`，并为对照组使用独立批次路径。

```powershell
python -B run.py all --config configs/training/astgnn/baseline_local.json `
  --override configs/training/astgnn/astgnn1_D0_T1/overrides/prediction_ic.json `
  --output "results/astgnn/astgnn1_D0_T1/${batch}_prediction_ic" `
  --log-dir "logs/training/astgnn/astgnn1_D0_T1/${batch}_prediction_ic"
```

## 复用冻结因子拟合 LightGBM

因子导出由 `training.train` 的 `--factor-dir` 提供。以下命令沿用上面定义的 `$batch`，先从现有 D1 大面板导出三年冻结因子，再用这些因子拟合 LambdaRank。

```powershell
$year = 2018
$factorRun = "results/astgnn/astgnn1_D1_T1/${batch}_factors"

python -m training.train --config configs/training/astgnn/baseline_local.json `
  --first-prediction-year $year --last-prediction-year $year `
  --output "$factorRun/predictions.csv" `
  --log-file "logs/training/astgnn/astgnn1_D1_T1/${batch}_factors/seed_3407.log" `
  --checkpoint-dir "$factorRun/checkpoints" `
  --factor-dir "$factorRun/factors" --export-lookback-years 3

python -m training.refit_lightgbm `
  --override configs/training/astgnn/astgnn1_D0_T1/overrides/lgb_lambdarank.json `
  --factor-file "$factorRun/factors/factors_$year.pt" `
  --output "results/astgnn/astgnn1_D0_T1/${batch}_lgb_lambdarank/predictions.csv"
```

重新拟合从因子包加载该次运行的基线模型配置，再应用本组 LightGBM 覆盖。LambdaRank 每个交易日一个排序组，同日收益相同的股票使用相同等级。`lightgbm.relevance_bins` 控制组内分档数，5 档的标签是 0–4，10 档的标签是 0–9。两组均按验证 NDCG@50 选轮，可用同一份冻结因子比较样本外 Q1 和空头超额。Huber 使用连续收益标签及验证 Huber 损失。回看年数最后跑，从同一份冻结因子包按日期截取 1、2、3 年，共用验证和预测段。导出 3 年因子时，基线树仍只拟合最近 1 年。

每个预测输出旁保存生效配置。树模型重新拟合的快照另外记录选轮次的指标、值和最佳轮次。正式比较使用逐年 RankIC、RankICIR 和头部组合收益。

## 服务器四卡六种子

从 `Code` 目录用 `training.ensemble` 的 `--seeds` 参数指定六个不同的种子。下面的示例使用大面板，直接训练、打分和集成。

```bash
batch="$(date +%Y%m%d_%H%M%S)_prediction_ic"
output="results/astgnn/astgnn1_D0_T1/$batch"
python -m training.ensemble \
  --config configs/training/astgnn/server_six_seeds.json \
  --override configs/training/astgnn/astgnn1_D0_T1/overrides/prediction_ic.json \
  --data dataset/output/day_panel_2006_2026_labeled.parquet \
  --first-prediction-year 2018 --last-prediction-year 2018 \
  --seeds 0 47 3407 1 2 1234 \
  --output-dir "$output" \
  --log-dir "logs/training/astgnn/astgnn1_D0_T1/$batch" \
  --checkpoint-dir "$output/checkpoints"
```

省略 `--override` 可跑基线。默认训练 20 轮。六个种子按输入顺序绑定逻辑卡 0、1、2、3、0、1，同时启动六个进程。用 `CUDA_VISIBLE_DEVICES` 选择物理卡，逻辑卡 0 和 1 各需容纳两个训练进程。

`predict1.parquet` 至 `predict6.parquet` 对应种子输入顺序。最终 `predict.parquet` 按日期、证券、验证年和预测年对齐，对六个 LightGBM 分数 C 取算术平均。结果目录保存生效配置、运行清单和检查点，指定的日志目录保存 `main.log` 及各 seed 日志。恢复同一批次时，沿用原配置和路径并加 `--resume`。
