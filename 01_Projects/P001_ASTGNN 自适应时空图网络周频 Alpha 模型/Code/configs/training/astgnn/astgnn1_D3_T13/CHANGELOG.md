# astgnn1_D3_T13 变更记录

## 基线与改动

- T13 以 [T2](../astgnn1_D1_T2/astgnn1_D1_T2.json) 为训练基线，使用 [D3 数据集配置](../../../dataset/astgnn/D3.json)。
- 输入切换为 `dataset/astgnn/D3/P1`，`data.window_normalization` 设为 `fully_preprocessed`。沿用 D2 的窗口筛选、前向填充和相对量纲调整。
- 仅使用完整落在 2007–2016 年的 30 日窗口拟合六个特征的冻结参数。按中位数 ± 7 倍原始 MAD 截尾，再计算均值和总体标准差。所有日期共用 `frozen_stats_2007_2016.npz` 中的参数，训练和预测直接读取标准化后的特征。

## 配置与验证

- [T13 配置](astgnn1_D3_T13.json) 使用独立实验名 `astgnn1_D3_T13` 和检查点目录 `checkpoints/astgnn_D3_T13`。
- 沿用 T2 的模型、MSE 目标和 ASTGNN 直接打分设置。正式配置覆盖 2018–2026 年，每年使用十年训练期和一年验证期，每个种子训练 20 轮，共 54 组年度模型。
- D3/P1 已发布，合成数据已验证冻结统计量与训练读取器。