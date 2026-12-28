# astgnn1_D1_T8 变更记录

## 基线与改动

- T8 承接原 T7 的可微 RankIC 实验，以 [T1](../astgnn1_D1_T1/astgnn1_D1_T1.json) 为基线，设置 `loss.prediction_objective = "rankic"`、`loss.rankic_temperature = 0.1`。对预测分数和未来收益率分别做截面标准化及 Sigmoid 软排序，再对两组软名次计算负 Pearson 相关系数。
- I-FGSM 的 3 步扰动、正常样本和最终对抗样本均使用可微 RankIC 损失。ASTGNN 按验证期日均可微 RankIC 损失最低选轮。最终分数由 LightGBM 回归生成，LightGBM 按验证集 L2 选轮。

## 配置与验证

- [T8 配置](astgnn1_D1_T8.json) 使用独立实验名 `astgnn1_D1_T8` 和检查点目录 `checkpoints/astgnn_D1_T8`。
- 单种子与集成入口均可解析配置。原 T7 编号下已校验分块软排序的损失值与梯度，并用真实行情抽样数据在 GPU 上训练 2 轮。ASTGNN 选中第 1 轮，LightGBM 输出 1,211 条有效分数。完整 D1/P1 滚动训练待跑。
