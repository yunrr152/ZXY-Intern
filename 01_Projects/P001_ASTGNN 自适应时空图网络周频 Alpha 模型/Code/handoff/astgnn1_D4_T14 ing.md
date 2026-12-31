## 1 实验信息

- 数据集：astgnn/D4/P1
- 基线实验：astgnn1_D1_T2
- 实验配置：configs/training/astgnn/astgnn1_D4_T14/astgnn1_D4_T14.json
- 数据配置：configs/dataset/astgnn/D4.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。

## 2 实验目的

评估进行窗口内量纲调整之后，整个窗口内统一标准化改为每日截面标准化对 ASTGNN 预测表现的影响。

## 3 本次改动

先按股票填充和筛选 30 日行情窗口，再将五列价格除以决策日收盘价、成交量除以决策日成交量进行量纲调整。对每个决策日的有效股票，按窗口位置和特征分别进行 3 × 1.4826 MAD 截尾与 Z-score 标准化。30 日、6 列共 180 组截面，标准差低于 0.0001 的列置零。
```powershell
python run.py build --dataset-config configs/dataset/astgnn/D4.json
  
$batch = Get-Date -Format 'yyyyMMdd_HHmmss_fff'

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D4_T14/astgnn1_D4_T14.json `
  --data dataset/astgnn/D4/P1 `
  --split-plan dataset/astgnn/D4/P1/splits/rolling_2018_2026.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --device cuda:0 `
  --output-dir "results/astgnn/astgnn1_D4_T14/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D4_T14/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D4_T14/$batch"
  
```
## 4 本地验证
## 5 正式训练与预测

```powershell
python -B run.py all --ensemble `
  --dataset-config configs/dataset/astgnn/D4.json `
  --config configs/training/astgnn/astgnn1_D4_T14/astgnn1_D4_T14.json
```
