## 1 实验信息

- 数据集：astgnn/D1/P1
- 基线实验：astgnn1_D1_T2
- 实验配置：configs/training/astgnn/astgnn1_D1_T6/astgnn1_D1_T6.json
- 数据配置：configs/dataset/astgnn/D1.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。正式训练使用四卡六种子配置。

## 2 实验目的

在与 T2 相同的数据、切分和训练设置下，正常样本、I-FGSM 的 3 步扰动和对抗样本均使用负 IC损失。

## 3 本次改动

T6 在 T2 的基础上，修改预测损失，对抗损失和对抗样本的更新方式为ic形式。

```powershell
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_single"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T6/astgnn1_D1_T6.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --output-dir "results/astgnn/astgnn1_D1_T6/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T6/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T6/$batch"
```
## 4 本地验证


## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
- 请求获得每个调仓日每个票池内的Q1和Q10的具体股票代码，得分和排名
-  `freq=5`和`freq=10`的回测对比

