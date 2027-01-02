# astgnn1_D3_T18 变更记录

## 基线与改动

- 基于 [T13 配置](../astgnn1_D3_T13/astgnn1_D3_T13.json)，使用 `dataset/astgnn/D3/P1` 和 2007–2016 年拟合的冻结标准化参数。
- 将 `model.tgc.graph_embed_dim` 从 `16` 改为 `32`，每只股票用于学习邻接矩阵的节点嵌入由 16 维增至 32 维。TGC 输出维度 `model.tgc.hidden_dim` 为 `64`。
- [T18 配置](astgnn1_D3_T18.json) 使用实验名 `astgnn1_D3_T18` 和检查点目录 `checkpoints/astgnn_D3_T18`。

## 配置与验证

- 已逐项核对 JSON。相对 T13，配置差异为图嵌入维度、实验名和检查点目录。
- 2018 年单种子试跑及正式滚动训练待执行。[T18 handoff](../../../../handoff/astgnn1_D3_T18.md)
