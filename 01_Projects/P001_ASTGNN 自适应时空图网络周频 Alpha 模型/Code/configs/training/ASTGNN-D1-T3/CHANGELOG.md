# ASTGNN-D1-T3 变更记录

## 基线与改动

- 在 D1 前向填充基线上开展对照实验。本地单种子对照使用 [T1 的 baseline_local.json](../ASTGNN-D1-T1/baseline_local.json)。
- 比较窗口零填充和相对量纲，ASTGNN 的 IC 预测损失、因子正交权重、对抗步数、图嵌入维度和学习率。
- 比较 LightGBM 的回归目标、LambdaRank 分档、叶子数和因子回看年数。部分树模型对照复用冻结因子。

## 配置与验证

- [overrides/](overrides/)保存各方案的覆盖配置，[runs/](runs/)保存历史生效配置和集成清单。
- [实验方案与指标](../../../training/ASTGNN-D1-V2.md)记录 21 项对照及部分本地结果。历史快照包括 2018 年零填充和前向填充双种子实验、LightGBM 参数对照，以及相对量纲试跑。
