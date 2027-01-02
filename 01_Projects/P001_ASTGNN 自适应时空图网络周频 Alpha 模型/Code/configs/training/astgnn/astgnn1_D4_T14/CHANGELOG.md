# astgnn1_D4_T14 变更记录

## 基线与改动

- T14 以 [T2](../astgnn1_D1_T2/astgnn1_D1_T2.json) 为训练基线，使用 [D4 数据集配置](../../../dataset/astgnn/D4.json)。
- 输入切换为 `dataset/astgnn/D4/P1`，`data.window_normalization` 设为 `fully_preprocessed`。沿用 D2 的窗口筛选、前向填充和相对量纲调整。
- 每个决策日按窗口位置和特征分别在有效股票间做截面标准化。截尾边界为截面中位数 ± `7 × 原始 MAD`，倍数和尺度与 D2、D3 一致，截尾后标准差低于 `0.0001` 的截面输出零。建库写入处理完成的特征，训练和预测直接读取。

## 配置与验证

- [T14 配置](astgnn1_D4_T14.json) 使用独立实验名 `astgnn1_D4_T14` 和检查点目录 `checkpoints/astgnn_D4_T14`。
- 沿用 T2 的模型、MSE 目标和 ASTGNN 直接打分设置。正式配置覆盖 2018–2026 年，每年使用十年训练期和一年验证期，每个种子训练 20 轮，共 54 组年度模型。
- 合成数据已验证每日截面标准化与训练读取器。