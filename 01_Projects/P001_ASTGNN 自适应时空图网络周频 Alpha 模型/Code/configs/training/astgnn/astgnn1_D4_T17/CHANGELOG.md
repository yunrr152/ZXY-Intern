# astgnn1_D4_T17 变更记录

## 基线与改动

- 从 [T14 配置](../astgnn1_D4_T14/astgnn1_D4_T14.json) 派生，沿用 `dataset/astgnn/D4/P1`。按决策日、窗口位置和特征做每日截面标准化，先按截面中位数 ± `7 × 原始 MAD` 截尾。
- 将 `lightgbm.enabled` 设为 `true`。冻结 ASTGNN 最佳验证轮次的权重，用训练期最后一年的 64 维因子拟合 LightGBM，按验证集 L2 选择最佳迭代。预测分数 `C` 由 LightGBM 输出。
- [T17 配置](astgnn1_D4_T17.json) 使用实验名 `astgnn1_D4_T17` 和检查点目录 `checkpoints/astgnn_D4_T17`。

## 配置与验证

- 已核对 JSON。相对 T14，差异仅有 LightGBM 开关、实验名和检查点目录。
- 单年试跑和正式滚动训练待执行。执行命令见 [T17 handoff](<../../../../handoff/astgnn1_D4_T17 ing.md>)。
