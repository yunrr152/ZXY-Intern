## 1 实验信息

- 数据集为 `astgnn/D3/P1`，共用 2007–2016 年拟合的冻结标准化参数。[D3 数据配置](../configs/dataset/astgnn/D3.json)
- 对照组为 T13。两组均采用 MSE 训练和 ASTGNN 直接打分。[T13 handoff](astgnn1_D3_T13.md)
- 正式预测期为 2018–2026 年，每轮使用 10 年训练期和 1 年验证期。种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每组训练 20 轮，共 54 组年度模型。[T18 实验配置](../configs/training/astgnn/astgnn1_D3_T18/astgnn1_D3_T18.json)

## 2 实验目的

在同一 D3 数据集和训练设置下，对比 16 维与 32 维股票图嵌入对 ASTGNN 预测表现的影响。

## 3 本次改动

TGC 用股票节点嵌入的内积计算邻接权重。T18 将 `model.tgc.graph_embed_dim` 从 `16` 增至 `32`，TGC 输出维度 `model.tgc.hidden_dim` 为 `64`。预测分数 `C` 取自 ASTGNN 打分头。

## 4 本地验证

配置已核对，训练和预测待验证。在 `Code` 目录执行以下命令，用 2018 年、种子 `3407` 和 1 轮训练与 T13 的对应试跑对照。

```powershell
python -B run.py build --dataset-config configs/dataset/astgnn/D3.json

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D3_T18/astgnn1_D3_T18.json `
  --data dataset/astgnn/D3/P1 `
  --split-plan dataset/astgnn/D3/P1/splits/rolling_2018_2026.json `
  --last-prediction-year 2018 --epochs 1 --seeds 3407 --workers 1
```

核对运行配置中的图嵌入维度、预测表中的有限分数，以及与 T13 对应试跑的日期和股票键。

## 5 正式训练与预测

```powershell
python -B run.py all --ensemble `
  --dataset-config configs/dataset/astgnn/D3.json `
  --config configs/training/astgnn/astgnn1_D3_T18/astgnn1_D3_T18.json
```

正式结果按相同预测年度、股票池和调仓频率与 T13 对比 RankIC 和回测表现。
