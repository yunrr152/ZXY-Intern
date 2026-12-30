## 1 实验信息

- 数据集：astgnn/D1/P1
- 基线实验：astgnn1_D1_T2
- 实验配置：configs/training/astgnn/astgnn1_D1_T3/astgnn1_D1_T3.json
- 数据配置：configs/dataset/astgnn/D1.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。正式训练使用四卡六种子配置。

## 2 实验目的

在与 T2 相同的数据、切分和训练设置下，对比缺失值前向填充与缺失值零填充的结果。

## 3 本次改动

T3 在 T2 的基础上，仅修改数据预处理阶段的缺失值填充方式，将 `data.window_fill` 从 `forward` 修改为 `zero`。
- T2 前向填充：对窗口内缺失的行情特征，使用该股票对应特征最近一个历史有效值进行填充。
- T3 零填充：对行情特征完成 MAD 截尾和标准化后，将窗口内缺失的特征值填充为 0。
其他保持一致。

```powershell
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_single"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T3/astgnn1_D1_T3.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --output-dir "results/astgnn/astgnn1_D1_T3/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T3/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T3/$batch"
```

## 4 本地验证

- 本地数据切分：同 astgnn_D1_T2
- 运行范围：
	- `astgnn1_D1_T3`，批次`20261230_144346_415_single`，预测年度 **2018**，seed **`3407`**，ASTGNN 训练1 轮，零填充。
- 训练：
	- 通过。ASTGNN 有效训练日2,392 日，跳过0 日；训练损失 `0.180142`，验证损失 `0.00531348`，该轮耗时 283.1 秒，已保存预测模型。
- 预测：
	- 通过。从已保存的模型生成 `predict.parquet`，耗时 **32.6  秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。产物共243 个交易日、3,478 只不同证券、745,805 个有效分数，输出表中的分数无缺失或非有限值。从启动到最终预测结果落盘共 **404.16秒**。
-  设备与显存：
	- 使用 `cuda:0`，显卡为NVIDIA GeForce RTX 3050 4GB Laptop GPU。整卡显存**采样峰值为3,970MiB**，约占 4 GiB 容量的97%。PyTorch 已分配显存峰值为761.17 MiB，保留显存峰值为3,550 MiB。进程常驻内存峰值约 **5.57 GiB**。


## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
- 请求获得每个调仓日每个票池内的Q1和Q10的具体股票代码，得分和排名
- `freq=5`和`freq=10`的回测对比
