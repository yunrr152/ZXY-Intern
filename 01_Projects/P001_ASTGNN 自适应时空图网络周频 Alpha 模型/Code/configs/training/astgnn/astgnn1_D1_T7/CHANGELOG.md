# astgnn1_D1_T7 变更记录

## 基线与改动

- T7 以 [T1](../astgnn1_D1_T1/astgnn1_D1_T1.json) 为基线，将 `loss.prediction_objective` 改为 `ic`。对正常样本和最终生成的对抗样本分别计算负 Pearson IC，ASTGNN 按验证期日均负 Pearson IC 最低选轮。
- `adversarial.objective = "mse"` 沿用 T1 的扰动生成方式。I-FGSM 每步按 MSE 对输入的梯度符号更新，并投影回扰动范围。迭代 3 步，步长为 `0.005`，扰动上限为 `0.01`。
- 正交损失和对抗损失的权重均为 `0.01`。最终分数由 LightGBM 回归生成，LightGBM 按验证集 L2 选轮。

## 配置与验证

- [T7 配置](astgnn1_D1_T7.json) 使用独立实验名 `astgnn1_D1_T7` 和检查点目录 `checkpoints/astgnn_D1_T7`。
- 单种子与集成入口均可解析配置。用固定截面分别核对 MSE 生成的扰动、正常与对抗样本的 IC 损失，以及验证损失。完整 D1/P1 滚动训练待跑。
