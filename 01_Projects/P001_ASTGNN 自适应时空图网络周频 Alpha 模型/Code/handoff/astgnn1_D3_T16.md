## 1 实验信息

- 数据集：astgnn/D3/P1
- 基线实验：astgnn1_D3_T13
- 实验配置：configs/training/astgnn/astgnn1_D3_T16/astgnn1_D3_T16.json
- 数据配置：configs/dataset/astgnn/D3.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。

## 2 实验目的

在T13的基础上开启LightGBM，衡量将 ASTGNN 的因子交给 LightGBM 打分对预测表现的影响。
## 3 本次改动

在D3_T13的基础上启用 `lightgbm.enabled`。每个预测年度、每个种子恢复验证损失最低的 ASTGNN 权重，冻结后提取 64 维因子。LightGBM 以训练期最后一年的因子和原标签拟合 GBDT 回归模型，沿用T1的原始配置，按验证年选择最佳迭代，再对预测年输出分数 `C`。
```powershell
python run.py build --dataset-config configs/dataset/astgnn/D3.json
  
$batch = Get-Date -Format 'yyyyMMdd_HHmmss_fff'

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D3_T16/astgnn1_D3_T16.json `
  --data dataset/astgnn/D3/P1 `
  --split-plan dataset/astgnn/D3/P1/splits/rolling_2018_2026.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --device cuda:0 `
  --output-dir "results/astgnn/astgnn1_D3_T16/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D3_T16/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D3_T16/$batch"
  
```


## 4 本地验证
本地数据切分：同T12
- 运行范围：
	- `astgnn1_D3_T16`，批次 `20261231_150853_195`，数据集 `astgnn/D3/P1`，预测年度 **2018**，seed **`3407`**。ASTGNN 训练 **1 轮**。LightGBM 已启用，使用 ASTGNN 提取的64 维因子做 GBDT 回归，最多 **3 轮**。
- 训练：
	- 通过。ASTGNN 有效训练日 **2,392 日**，跳过 **0 日**。训练损失 `0.175708`，验证损失 `0.00485888`，单轮含验证耗时 **265.9 秒**，已保存 `astgnn_2018.pt`。LightGBM 拟合耗时 **6.5 秒**，最佳迭代为第 **1** 轮，验证 L2 为 `0.00487391`。
- 预测：
	- 通过。同批次使用拟合完成的 LightGBM 生成预测，预测阶段耗时 **16.0 秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。实读 `predict.parquet` 核验，共 **243 个交易日、3,478 只不同证券、739,449 个有效分数**，分数无缺失或非有限值。从启动到最终预测结果落盘共 **353.77 秒（约 5 分 54 秒）**。
-  设备与显存：
	- 使用 `cuda:0`，显卡为 **NVIDIA GeForce RTX 3050 4GB Laptop GPU**。整卡显存采样峰值为 **3,970 MiB**，约占 4 GiB 容量的 **96.9%**。PyTorch 已分配显存峰值为 **745.15 MiB**，保留显存峰值为 **3,504 MiB**。进程常驻内存峰值约 **6.00 GiB**

## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
- 请求获得每个调仓日每个票池内的Q1和Q10的具体股票代码，得分和排名
-  `freq=5`和`freq=10`的回测对比

