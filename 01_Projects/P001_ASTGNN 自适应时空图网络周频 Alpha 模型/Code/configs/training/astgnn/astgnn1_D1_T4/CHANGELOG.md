# astgnn1_D1_T4 变更记录

## 基线与改动

- T4 以 [T1](../astgnn1_D1_T1/astgnn1_D1_T1.json) 为基线，将 `adversarial.steps` 从 3 改为 1。每次生成训练用对抗样本时，I-FGSM 迭代 1 次。
- 扰动上限 `epsilon = 0.01`、单步步长 `step_size = 0.005` 和对抗损失权重 `lambda_adv = 0.01` 均沿用 T1。输入窗口采用前向填充，最终由 LightGBM 回归打分。

## 配置与验证

- [T4 配置](astgnn1_D1_T4.json) 使用独立实验名 `astgnn1_D1_T4` 和检查点目录 `checkpoints/astgnn_D1_T4`。
- 已用单种子和集成训练入口加载配置，并逐项对照 T1。唯一的训练参数差异是对抗迭代步数。
