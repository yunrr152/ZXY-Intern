## 1 实验信息

- 数据集：astgnn/D1/P1
- 基线实验：astgnn1_D1_T1
- 实验配置：configs/training/astgnn/astgnn1_D1_T3/astgnn1_D1_T3.json
- 数据配置：configs/dataset/astgnn/D1.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。正式训练使用四卡六种子配置。

## 2 实验目的

在与 T1 相同的数据、切分和训练设置下，对比缺失值前向填充与缺失值零填充的结果。

## 3 本次改动

T3 在 T1 的基础上，仅修改数据预处理阶段的缺失值填充方式，将 `data.window_fill` 从 `forward` 修改为 `zero`。
- T1 前向填充：对窗口内缺失的行情特征，使用该股票对应特征最近一个历史有效值进行填充。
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

$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_dual"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T3/astgnn1_D1_T3.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 0 47 `
  --workers 2 `
  --output-dir "results/astgnn/astgnn1_D1_T3/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T3/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T3/$batch"
```

## 4 本地验证

- 本地数据切分：同 astgnn_D1_T1
- 运行范围：
	- `astgnn1_D1_T3`，批次 `20261228_094049_967_single`，预测年度 **2018**，seed **`3407`**，ASTGNN 训练1 轮，LightGBM 最多迭代3 轮。
- 训练：
	- 通过。ASTGNN 有效训练日2,392 日，跳过0 日；训练损失 `0.180142`，验证损失 `0.00531348`，该轮耗时 241.6 秒，已保存预测模型。
- 独立预测：
	- 通过。从已保存的模型生成 `predict.parquet`，耗时 **13.3  秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。产物共243 个交易日、3,478 只不同证券、745,805 个有效分数，输出表中的分数无缺失或非有限值。从启动到最终预测结果落盘共 **320.43 秒（5 分 20 秒）**。
-  设备与显存：
	- 使用 `cuda:0`，显卡为NVIDIA GeForce RTX 3050 4GB Laptop GPU。整卡显存**采样峰值为3,970MiB**，约占 4 GiB 容量的97%。PyTorch 已分配显存峰值为761.17 MiB，保留显存峰值为3,550 MiB。进程常驻内存峰值约 **6.12 GiB**。
- 双种子验证：
	- T3 批次 `20261228_095630_022_dual`，预测2018 年，使用种子 `0` 和 `47`，各训练 **1 轮**。两个进程在同一张 RTX 3050 4GB Laptop GPU 上并行，每个进程使用 4 个 PyTorch CPU 线程，从启动到集成结果落盘共 **1,066.03 秒（17 分 46 秒）**。
		-  seed `0`：训练损失 `0.180804`，验证损失 `0.00539683`，LightGBM 最佳迭代为第 1 轮，验证 L2 为 `0.00491570`。
	    - seed `47`：训练损失 `0.181559`，验证损失 `0.00532912`，LightGBM 最佳迭代为第 1 轮，验证 L2 为 `0.00491504`。
	- 整卡显存采样峰值为 **3,965 MiB**，约占 4 GiB 容量的96.8%，GPU 利用率采样峰值为100%。两个种子进程各自的 PyTorch 已分配显存峰值均为 **761.17 MiB**，保留显存峰值均为 **3,550 MiB**。主进程和两个子进程在同一采样时点的系统内存 RSS 合计峰值为 **10.29 GiB**。


## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
- `freq=5`和`freq=10`的回测对比
