# astgnn1_D1_T6 变更记录

## 基线与改动

- T6 以 [T2](../astgnn1_D1_T2/astgnn1_D1_T2.json) 为基线，将 `loss.prediction_objective` 从 `mse` 改为 `ic`。ASTGNN 以每日有效股票截面上预测分数与未来收益率的负 Pearson 相关系数作为预测损失。
- 正常样本、I-FGSM 的 3 步扰动和对抗样本均使用负 IC 损失。ASTGNN 选择验证期日均预测损失最低的轮次。正交和对抗损失权重均沿用 T2 的 `0.01`，最终由 ASTGNN 直接打分。

## 配置与验证

- [T6 配置](astgnn1_D1_T6.json) 使用独立实验名 `astgnn1_D1_T6` 和检查点目录 `checkpoints/astgnn_D1_T6`。
- 已通过单种子和集成训练入口的配置解析校验，并逐项对照 T2。
- 在早期启用 LightGBM 的流程验证中，使用真实行情抽样数据在 GPU 上训练 2 轮，训练、验证和预测分别取 5、4、2 个交易日。ASTGNN 选中第 2 轮，LightGBM 输出 1,211 条有效分数。该测试仅验证流程，完整 D1/P1 滚动训练待跑。
