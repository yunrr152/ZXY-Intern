## 1 实验信息

- 数据集：astgnn/D1/P1
- 基线实验：astgnn1_D1_T2
- 实验配置：configs/training/astgnn/astgnn1_D1_T4/astgnn1_D1_T4.json
- 数据配置：configs/dataset/astgnn/D1.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。正式训练使用四卡六种子配置。

## 2 实验目的

在与 T2 相同的数据、切分和训练设置下，对比对抗训练迭代次数由3次降为1次的影响。

## 3 本次改动

T4 在 T2的基础上，仅修改 I-FGSM 对抗训练中的扰动迭代次数，将 `adversarial.steps` 从 3 减少至 1。

```powershell
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_single"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T4/astgnn1_D1_T4.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --output-dir "results/astgnn/astgnn1_D1_T4/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T4/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T4/$batch"
```
## 4 本地验证

- 本地数据切分：同 astgnn_D1_T2
- 运行范围：
	- `astgnn1_D1_T4`，批次 `20261230_145146_746_single`，预测年度 **2018**，seed **`3407`**，ASTGNN 训练 **1 轮**，I-FGSM 对抗迭代 **1 次**。
- 训练：
	- 通过。ASTGNN 有效训练日2,392 日，跳过0 日；训练损失 `0.181449`，验证损失 `0.00534460`，该轮耗时 203.2 秒，已保存预测模型。
- 独立预测：
	- 通过。从已保存的模型生成 `predict.parquet`，耗时 **21.6 秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。产物共243 个交易日、3,478 只不同证券、745,805 个有效分数，输出表中的分数无缺失或非有限值。从启动到最终预测结果落盘共 **242.9 秒**。
-  设备与显存：
	- 使用 `cuda:0`，显卡为NVIDIA GeForce RTX 3050 4GB Laptop GPU。整卡显存**采样峰值为3,970 MiB**，约占 4 GiB 容量的97%。PyTorch 已分配显存峰值为757.76 MiB，保留显存峰值为3,550 MiB。进程常驻内存峰值约 **5.51 GiB**。


## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
- 请求获得每个调仓日每个票池内的Q1和Q10的具体股票代码，得分和排名
-  `freq=5`和`freq=10`的回测对比
