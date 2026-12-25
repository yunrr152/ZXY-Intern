# astgnn1_D1_T2 变更记录

## 基线与改动

- 从 [T1 的 baseline_local.json](../baseline_local.json)继承 D1/P1、2018 年预测、seed `3407`、前向填充和一轮训练。
- [astgnn1_D1_T2.json](astgnn1_D1_T2.json)将实验名设为 `astgnn1_D1_T2`，并将 `lightgbm.enabled` 设为 `false`。
- 按验证集选择最佳 ASTGNN 轮次。最终预测表的 `C` 直接来自该 ASTGNN 模型的打分头。

## 配置与验证

- 用 `--config` 加载 T1，再用 `--override` 加载 T2 JSON。每个批次分别写入 `results/astgnn/astgnn1_D1_T2/<批次>/` 和 `logs/training/astgnn/astgnn1_D1_T2/<批次>/`。
- ASTGNN 直出代码已通过合成数据训练、预测和回放测试。T2 的正式 D1 数据验证待跑。
