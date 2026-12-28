## 1 实验信息

- 数据集：astgnn/D1/P1
- 基线实验：astgnn1_D1_T1
- 实验配置：configs/training/astgnn/astgnn1_D1_T4/astgnn1_D1_T4.json
- 数据配置：configs/dataset/astgnn/D1.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。正式训练使用四卡六种子配置。

## 2 实验目的

在与 T1 相同的数据、切分和训练设置下，对比对抗训练迭代次数由3次降为1次的影响。

## 3 本次改动

T4 在 T1 的基础上，仅修改 I-FGSM 对抗训练中的扰动迭代次数，将 `adversarial.steps` 从 3 减少至 1。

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
  
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_dual"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T4/astgnn1_D1_T4.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 0 47 `
  --workers 2 `
  --output-dir "results/astgnn/astgnn1_D1_T4/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T4/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T4/$batch"
```
## 4 本地验证

- 本地数据切分：同 astgnn_D1_T1
- 运行范围：
	- `astgnn1_D1_T4`，批次 `20261228_101703_730_single`，预测年度 **2018**，seed **`3407`**，ASTGNN 训练 **1 轮**，LightGBM 最多迭代 **3 轮**，I-FGSM 对抗迭代 **1 次**。
- 训练：
	- 通过。ASTGNN 有效训练日2,392 日，跳过0 日；训练损失 `0.181449`，验证损失 `0.00534460`，该轮耗时 267.5 秒，已保存预测模型。
- 独立预测：
	- 通过。从已保存的模型生成 `predict.parquet`，耗时 **39.2 秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。产物共243 个交易日、3,478 只不同证券、745,805 个有效分数，输出表中的分数无缺失或非有限值。从启动到最终预测结果落盘共 **422.42 秒（7 分 2 秒）**。
-  设备与显存：
	- 使用 `cuda:0`，显卡为NVIDIA GeForce RTX 3050 4GB Laptop GPU。整卡显存**采样峰值为3,970 MiB**，约占 4 GiB 容量的97%。PyTorch 已分配显存峰值为757.76 MiB，保留显存峰值为3,550 MiB。进程常驻内存峰值约 **5.6 GiB**。
- 双种子验证：
	- T4 批次 `20261228_150325_556_dual` ，预测年度 2018 年，使用种子 `0` 和 `47`，各训练 **1 轮**，I-FGSM 对抗迭代 **1 次**。两个进程在同一张 RTX 3050 4GB Laptop GPU 上并行，每个进程使用 4 个 PyTorch CPU 线程，从启动到最终落盘共 **1,012.58 秒（约 16 分 53 秒）**。
        - Seed `0` 的训练损失为 `0.180720`，验证损失为 `0.00536230`，该轮耗时 **688.0 秒**，LightGBM 验证 L2 为 `0.00491552`。
        - Seed `47` 的训练损失为 `0.181003`，验证损失为 `0.00534835`，该轮耗时 **686.7 秒**，LightGBM 验证 L2 为 `0.00491255`。
    - 整卡显存采样峰值为 **3,951 MiB**，约占 4 GiB 容量的 96.5%，GPU 利用率采样峰值为 100%。两个种子进程各自的 PyTorch 已分配显存峰值均为 **757.76 MiB**，保留显存峰值均为 **3,550 MiB**。主进程和两个子进程在同一采样时点的系统内存 RSS 合计峰值为 **10.83GiB**。


## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
-  `freq=5`和`freq=10`的回测对比

