# astgnn1_D3_T16 变更记录

## 基线与改动

- 从 [T13 配置](../astgnn1_D3_T13/astgnn1_D3_T13.json) 派生，沿用 `dataset/astgnn/D3/P1`。各预测年度共用 2007–2016 年训练窗口拟合的冻结标准化参数。
- 将 `lightgbm.enabled` 设为 `true`。冻结 ASTGNN 最佳验证轮次的权重，用训练期最后一年的 64 维因子拟合 LightGBM，按验证集 L2 选择最佳迭代。预测分数 `C` 由 LightGBM 输出。
- [T16 配置](astgnn1_D3_T16.json) 使用实验名 `astgnn1_D3_T16` 和检查点目录 `checkpoints/astgnn_D3_T16`。

## 配置与验证

- 已核对 JSON。相对 T13，差异仅有 LightGBM 开关、实验名和检查点目录。
- 单年试跑和正式滚动训练待执行。执行命令见 [T16 handoff](<../../../../handoff/astgnn1_D3_T16 ing.md>)。
