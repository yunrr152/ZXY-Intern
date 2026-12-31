# astgnn1_D2_T15 变更记录

## 基线与改动

- 从 [T12 配置](../astgnn1_D2_T12/astgnn1_D2_T12.json) 派生，沿用 `dataset/astgnn/D2/P1`。每个预测年度使用该轮十年训练期拟合滚动历史标准化参数。
- 将 `lightgbm.enabled` 设为 `true`。冻结 ASTGNN 最佳验证轮次的权重，用训练期最后一年的 64 维因子拟合 LightGBM，按验证集 L2 选择最佳迭代。预测分数 `C` 由 LightGBM 输出。
- [T15 配置](astgnn1_D2_T15.json) 使用实验名 `astgnn1_D2_T15` 和检查点目录 `checkpoints/astgnn_D2_T15`。

## 配置与验证

- 已核对 JSON。相对 T12，差异仅有 LightGBM 开关、实验名和检查点目录。
- 单年试跑和正式滚动训练待执行。执行命令见 [T15 handoff](<../../../../handoff/astgnn1_D2_T15 ing.md>)。
