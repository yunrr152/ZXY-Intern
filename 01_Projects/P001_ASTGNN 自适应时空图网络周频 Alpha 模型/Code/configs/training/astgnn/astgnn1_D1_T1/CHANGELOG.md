# astgnn1_D1_T1 变更记录

## 基线与改动

- 建立 D1/P1 的前向填充基线。使用 30 日行情窗口、六列特征和 `T+1` 至 `T+11` 的收益标签。
- 使用单路 GRU 和自适应图卷积生成 64 个因子，再由 LightGBM 回归生成最终分数。ASTGNN 采用 MSE 预测损失。
- 本地配置使用 seed `3407`，预测 2018 年。ASTGNN 训练一轮，LightGBM 最多提升三轮。

## 配置与验证

- 当前基线使用 [baseline_local.json](../baseline_local.json)，供 T2 和本地 astgnn1_D0_T1 实验对照加载。
- 2018 年前向填充实验已有训练与预测记录。参见[历史运行快照](runs/20261214_forward_fill_baseline_2018/predictions.csv.resolved_config.json)和[对应日志](../../../logs/training/astgnn_D1_T1/20261214_forward_fill_baseline_2018/predictions.log)。
