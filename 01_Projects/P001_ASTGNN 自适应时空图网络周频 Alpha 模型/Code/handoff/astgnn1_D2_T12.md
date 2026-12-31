## 1 实验信息

- 数据集：astgnn/D2/P1
- 基线实验：astgnn1_D1_T2
- 实验配置：configs/training/astgnn/astgnn1_D2_T12/astgnn1_D2_T12.json
- 数据配置：configs/dataset/astgnn/D2.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。

## 2 实验目的

调整归一化的顺序，针对D1进行修改，看将量纲调整移到截面标准化之前会有什么影响。

## 3 本次改动

先按股票填充和筛选 30 日行情窗口，再将五列价格除以决策日收盘价、成交量除以决策日成交量做窗口内量纲调整。每个预测年度从该轮十年训练期内的有效相对化窗口拟合六列统计量，使用 7 倍原始 MAD 截尾和 Z-score，MAD ≤ `1e-12` 时跳过截尾。
建库保存相对化窗口和年度统计量，训练、验证与预测读取窗口时应用该轮的同一套统计量。模型训练部分沿用T2进行。

```powershell
python run.py build --dataset-config configs/dataset/astgnn/D2.json
  
$batch = Get-Date -Format 'yyyyMMdd_HHmmss_fff'

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D2_T12/astgnn1_D2_T12.json `
  --data dataset/astgnn/D2/P1 `
  --split-plan dataset/astgnn/D2/P1/splits/rolling_2018_2026.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --device cuda:0 `
  --output-dir "results/astgnn/astgnn1_D2_T12/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D2_T12/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D2_T12/$batch"
  
```
## 4 本地验证

- 本地数据切分：
	- 按交易日历做年度滚动切分，每个预测年度使用此前10 年训练、1 年验证。样本按开仓日 `T+1` 所属年份划分，行情特征使用截至决策日 `T` 的30 个交易日。训练和验证各剔除10 个收益标签跨越阶段边界的决策日。训练读取本地生成的 `rolling_2018_2026.json`。
- 运行范围：
	- `astgnn1_D2_T12`，批次`20261231_141714_432`，预测年度 **2018**，seed **`3407`**，ASTGNN 训练**1 轮**，LightGBM 已关闭，直接输出 ASTGNN 得分。
- 训练：
	- 通过。ASTGNN 有效训练日2,392 日，跳过0 日；训练损失 `0.175199`，验证损失 `0.00508877`，该轮耗时309.1 秒，已保存预测模型。
- 预测：
	- 通过。从已保存的模型生成 `predict.parquet`，耗时 **26.3 秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。产物共243 个交易日、3,478 只不同证券、745,805 个有效分数，输出表中的分数无缺失或非有限值。从启动到最终预测结果落盘共 **384.88 秒（约 6 分 25 秒）。**
-  设备与显存：
	- 使用 `cuda:0`，显卡为NVIDIA GeForce RTX 3050 4GB Laptop GPU。整卡显存**采样峰值为3,970 MiB**，约占 4 GiB 容量的97%。PyTorch 已分配显存峰值为745.15 MiB，保留显存峰值为3,504 MiB。进程常驻内存峰值约 **5.51 GiB**。
	- 
## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
- 请求获得每个调仓日每个票池内的Q1和Q10的具体股票代码，得分和排名
-  `freq=5`和`freq=10`的回测对比

