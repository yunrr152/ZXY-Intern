# astgnn1_D1_T10 变更记录

## 基线与改动

- T10 以 [T2](../astgnn1_D1_T2/astgnn1_D1_T2.json) 为基线，将 `model.tgc.graph_embed_dim` 从 `16` 改为 `32`。该参数控制 TGC 构建自适应邻接矩阵时使用的股票节点嵌入维度。

## 配置与验证

- [T10 配置](astgnn1_D1_T10.json) 使用独立实验名 `astgnn1_D1_T10` 和检查点目录 `checkpoints/astgnn_D1_T10`。
- 沿用 T2 的 20 轮训练设置，关闭 LightGBM，由 ASTGNN 直接打分。已校验 JSON 并逐项对照 T2。完整 D1/P1 滚动训练待跑。
