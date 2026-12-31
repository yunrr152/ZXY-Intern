# astgnn1_D4_T17 LightGBM 打分对照

## 1 实验信息

- 数据集为 `astgnn/D4/P1`。按决策日、窗口位置和特征做每日截面标准化。 [数据配置](../configs/dataset/astgnn/D4.json)
- 与 T14 的 ASTGNN 直接打分结果配对比较。[基线 handoff](<astgnn1_D4_T14 ing.md>)
- 正式配置预测 2018–2026 年，每年使用 10 年训练期和 1 年验证期。种子为 `0`、`42`、`3407`、`1`、`2`、`1234`。每组 ASTGNN 训练 20 轮，共 54 组年度模型。[实验配置](../configs/training/astgnn/astgnn1_D4_T17/astgnn1_D4_T17.json)

## 2 实验目的

在 D4/P1 上衡量将 ASTGNN 的因子交给 LightGBM 打分对预测表现的影响。与 T14 使用相同的年度切分、模型训练设置和种子。

## 3 本次改动

启用 `lightgbm.enabled`。每个预测年度、每个种子恢复验证损失最低的 ASTGNN 权重，冻结后提取 64 维因子。LightGBM 以训练期最后一年的因子和原标签拟合 GBDT 回归模型，沿用学习率 `0.05`、最多 `31` 个叶子和最多 `3` 轮提升。按验证年 L2 选择最佳迭代，再对预测年输出分数 `C`。

## 4 本地验证

已逐项核对配置。训练和预测待验证。在 `Code` 目录执行以下命令，用 2018 年、种子 `3407` 和 1 轮 ASTGNN 训练验证流程。

```powershell
python -B run.py build --dataset-config configs/dataset/astgnn/D4.json

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D4_T17/astgnn1_D4_T17.json `
  --data dataset/astgnn/D4/P1 `
  --split-plan dataset/astgnn/D4/P1/splits/rolling_2018_2026.json `
  --last-prediction-year 2018 --epochs 1 --seeds 3407 --workers 1
```

检查日志中的最佳 LightGBM 迭代及验证 L2，确认输出分数均为有限值，并与相同年度和种子的 T14 结果核对预测键。

## 5 正式训练与预测

```powershell
python -B run.py all --ensemble `
  --dataset-config configs/dataset/astgnn/D4.json `
  --config configs/training/astgnn/astgnn1_D4_T17/astgnn1_D4_T17.json
```

正式结果使用相同年度、股票池和回测口径，与 T14 比较 RankIC 和回测表现。
