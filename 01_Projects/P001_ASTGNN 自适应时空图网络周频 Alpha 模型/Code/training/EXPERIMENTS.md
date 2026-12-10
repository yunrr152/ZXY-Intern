# ASTGNN 单变量实验

每次加载一份基线与一份实验覆盖。短跑覆盖 `local_smoke.yaml` 只把轮次改为 1。固定 30 日窗口、GRU 64 维、64 个因子及种子 3407。本轮使用本地单卡。

| 覆盖文件 | 单变量假设 |
| --- | --- |
| [orth_0005](configs/experiments/orth_0005.yaml) | 降低正交约束，比较因子相关性、有效秩和样本外排序。 |
| [orth_005](configs/experiments/orth_005.yaml) | 加强正交约束，比较因子相关性、有效秩和样本外排序。 |
| [ifgsm_1](configs/experiments/ifgsm_1.yaml) | 比较一次对抗扰动迭代。 |
| [ifgsm_2](configs/experiments/ifgsm_2.yaml) | 比较两次对抗扰动迭代。 |
| [graph_embed_8](configs/experiments/graph_embed_8.yaml) | 比较较小的 TGC 股票嵌入。 |
| [graph_embed_32](configs/experiments/graph_embed_32.yaml) | 比较较大的 TGC 股票嵌入。 |
| [lr_0003](configs/experiments/lr_0003.yaml) | 比较较小的 AdamW 学习率。 |
| [lr_003](configs/experiments/lr_003.yaml) | 比较较大的 AdamW 学习率。 |
| [lgb_huber](configs/experiments/lgb_huber.yaml) | 使用连续收益标签，按验证 MSE 选轮次。 |
| [lgb_lambdarank](configs/experiments/lgb_lambdarank.yaml) | 按交易日排序并以 NDCG 选轮次。ndcg_at 应匹配选股范围。 |
| [lgb_leaf_20](configs/experiments/lgb_leaf_20.yaml) | 将叶子最小样本数设为 20。20 与 LightGBM 默认值一致时可复用基线。 |
| [lgb_leaf_100](configs/experiments/lgb_leaf_100.yaml) | 将叶子最小样本数设为 100。20 与 LightGBM 默认值一致时可复用基线。 |
| [lgb_leaf_300](configs/experiments/lgb_leaf_300.yaml) | 将叶子最小样本数设为 300。20 与 LightGBM 默认值一致时可复用基线。 |
| [lgb_lookback_1](configs/experiments/lgb_lookback_1.yaml) | 最后运行。使用最近 1 年训练因子，共用验证和预测数据。 |
| [lgb_lookback_2](configs/experiments/lgb_lookback_2.yaml) | 最后运行。使用最近 2 年训练因子，共用验证和预测数据。 |
| [lgb_lookback_3](configs/experiments/lgb_lookback_3.yaml) | 最后运行。使用最近 3 年训练因子，共用验证和预测数据。 |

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

重新拟合从因子包加载该次运行的基线模型配置，再应用本组 LightGBM 覆盖。排序组按交易日分组，以收益的日内中间秩生成 0–4 档标签，使用验证 NDCG 选择轮次。`lightgbm.ndcg_at` 暂定 50，应按策略实际持仓范围设置。Huber 沿用连续收益和验证 MSE。回看年数最后跑，从同一份冻结因子包按日期截取 1、2、3 年，共用验证和预测段。导出 3 年因子时，基线树仍只拟合最近 1 年。

每个预测输出旁保存生效配置。树模型重新拟合的快照另外记录选轮次的指标、值和最佳轮次。正式比较使用逐年 RankIC、RankICIR 和头部组合收益。
