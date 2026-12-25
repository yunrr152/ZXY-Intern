# astgnn1_D0_T0 变更记录

## 基线与改动

- 记录 D0 阶段的早期日频 ASTGNN 实验，包括三分支 GRU、单路 GRU 集成，以及行业和 Wikidata 图先验试跑。
- 2017 年单路 GRU 集成快照采用 30 日窗口、六列行情特征和 64 个因子，使用种子 `0`、`47`、`427`。

## 配置与验证

- [2017 年单路 GRU 集成运行清单](runs/single_gru_ensemble/20261120_ensemble_2017/ensemble_run.json)保留了这次运行的生效配置。
- [历史日志](../../../../logs/training/astgnn/astgnn1_D0_T0/)记录了训练、集成和图先验试跑。该阶段的配置以各次运行快照为准。
