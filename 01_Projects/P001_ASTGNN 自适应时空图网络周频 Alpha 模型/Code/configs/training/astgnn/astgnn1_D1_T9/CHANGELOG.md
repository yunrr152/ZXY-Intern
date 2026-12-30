# astgnn1_D1_T9 变更记录

## 基线与改动

- T9 以 [T2](../astgnn1_D1_T2/astgnn1_D1_T2.json) 为基线，将 `loss.prediction_objective` 从 `mse` 改为 `rankic`，正常样本与最终对抗样本均使用可微 RankIC 损失。Sigmoid 软排序温度为 `0.1`，ASTGNN 按验证期日均可微 RankIC 损失最低选轮。
- 设置 `adversarial.objective = "mse"`，按 [T7](../astgnn1_D1_T7/astgnn1_D1_T7.json) 的方式生成对抗样本。I-FGSM 使用 MSE 对输入的梯度，迭代 3 步，步长为 `0.005`，扰动上限为 `0.01`。
- 正交损失和对抗损失权重均为 `0.01`。最终分数由 ASTGNN 直接生成。

## 配置与验证

- [T9 配置](astgnn1_D1_T9.json) 使用独立实验名 `astgnn1_D1_T9` 和检查点目录 `checkpoints/astgnn_D1_T9`。
- 已核对单种子与集成入口的配置解析，并用固定截面校验 MSE 扰动、可微 RankIC 训练损失及验证损失。完整 D1/P1 滚动训练待跑。
