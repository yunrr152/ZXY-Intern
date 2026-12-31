## 1 实验信息

- 数据集：astgnn/D1/P1
- 基线实验：astgnn1_D1_T2
- 实验配置：configs/training/astgnn/astgnn1_D1_T11/astgnn1_D1_T11.json
- 数据配置：configs/dataset/astgnn/D1.json
- 正式训练范围：预测 2018–2026 年，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 20 轮，共54 组。正式训练使用四卡六种子配置。

## 2 实验目的

在与 T2 相同的数据、切分和训练设置下， TGC 构建自适应邻接矩阵时使用的股票节点嵌入维度由16改为8.

## 3 本次改动

T6 在 T2 的基础上，仅修改 I-FGSM 对抗训练中的扰动迭代次数，将 `adversarial.steps` 从 3 增加至 5。

```powershell
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_single"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T9/astgnn1_D1_T9.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --output-dir "results/astgnn/astgnn1_D1_T9/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T9/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T9/$batch"
  
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_dual"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T9/astgnn1_D1_T9.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 0 47 `
  --workers 2 `
  --output-dir "results/astgnn/astgnn1_D1_T9/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T9/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T9/$batch"
```
## 4 本地验证

- 本地数据切分：同 astgnn_D1_T2
- 运行范围：
	- `astgnn1_D1_T5`，批次 `20261228_105617_376_single`，预测年度 **2018**，seed **`3407`**，ASTGNN 训练 **1 轮**，LightGBM 最多迭代 **3 轮**，I-FGSM 对抗迭代 **5 次**。
- 训练：
	- 通过。ASTGNN 有效训练日2,392 日，跳过0 日；训练损失 `0.180264`，验证损失 `0.00531361`，该轮耗时 323.8 秒，已保存预测模型。
- 独立预测：
	- 通过。从已保存的模型生成 `predict.parquet`，耗时 **23.1 秒**。预测决策日为 `2017-12-29` 至 `2018-12-27`。产物共243 个交易日、3,478 只不同证券、745,805 个有效分数，输出表中的分数无缺失或非有限值。从启动到最终预测结果落盘共 **407.73 秒（6 分 48 秒）**。
-  设备与显存：
	- 使用 `cuda:0`，显卡为NVIDIA GeForce RTX 3050 4GB Laptop GPU。整卡显存**采样峰值为3,970 MiB**，约占 4 GiB 容量的97%。PyTorch 已分配显存峰值为761.17 MiB，保留显存峰值为3,550 MiB。进程常驻内存峰值约 **5.76 GiB**。
- 双种子验证：
- **本地双种子并行时同样出现卡顿，本地运行期间需尽量减少其他操作。**
	-  T5 批次 `20261228_123756_488_dual`，预测年度 2018 年，使用种子 `0` 和 `47`，各训练 **1 轮**。两个进程在同一张 RTX 3050 4GB Laptop GPU 上并行，每个进程使用 4 个 PyTorch CPU 线程，从启动到集成结果落盘共 **1,227.58 秒（20 分 28 秒）**。
        - seed `0`：训练损失 `0.180759`，验证损失 `0.00536666`，ASTGNN 该轮耗时 **1,070.9 秒**，LightGBM 最佳迭代为第 1 轮，验证 L2 为 `0.00491392`。
        - seed `47`：训练损失 `0.181250`，验证损失 `0.00544583`，ASTGNN 该轮耗时 **1,065.3 秒**，LightGBM 最佳迭代为第 1 轮，验证 L2 为 `0.00491516`。
    - 整卡显存采样峰值为 **3,953 MiB**，约占 4 GiB 容量的 96.5%，GPU 利用率采样峰值为 100%。两个种子进程各自的 PyTorch 已分配显存峰值均为 **761.17 MiB**，保留显存峰值均为 **3,550 MiB**。主进程和两个子进程在同一采样时点的系统内存 RSS 合计峰值为 **9.29 GiB**。

## 5 请求执行

- 正式训练
- 6 个 seed 集成
- 双票池回测
- 因子保留查看
-  `freq=5`和`freq=10`的回测对比



## 6 后续实验配置

两组实验沿用 D1_T2 的模型与训练参数。下表链接到当前配置，折叠区保存本次编号调整时的训练配置快照。

| 交接文档 | 数据配置 | 训练配置 | 标准化方式 |
|---|---|---|---|
| [astgnn1_D2_T12](<astgnn1_D2_T12.md>) | [D2.json](../configs/dataset/astgnn/D2.json) | [T12 JSON](../configs/training/astgnn/astgnn1_D2_T12/astgnn1_D2_T12.json) | 滚动历史标准化 |
| [astgnn1_D3_T13](<astgnn1_D3_T13.md>) | [D3.json](../configs/dataset/astgnn/D3.json) | [T13 JSON](../configs/training/astgnn/astgnn1_D3_T13/astgnn1_D3_T13.json) | 固定历史标准化 |
| [astgnn1_D4_T14](<astgnn1_D4_T14 ing.md>) | [D4.json](../configs/dataset/astgnn/D4.json) | [T14 JSON](../configs/training/astgnn/astgnn1_D4_T14/astgnn1_D4_T14.json) | 每日截面标准化 |

<details>
<summary>astgnn1_D2_T12 训练配置快照</summary>

```json
{
  "experiment": {
    "name": "astgnn1_D2_T12"
  },
  "data": {
    "data": "dataset/astgnn/D2/P1",
    "seq_len": 30,
    "num_features": 6,
    "training_years": 10,
    "target_start_offset": 1,
    "target_end_offset": 11,
    "winsorize_mad_multiplier": 7,
    "min_window_coverage": 0.8,
    "min_stocks_per_cross_section": 2,
    "window_fill": "forward",
    "window_normalization": "rolling_standardized"
  },
  "rolling": {
    "first_prediction_year": 2018,
    "last_prediction_year": 2026
  },
  "runtime": {
    "device": "cuda:0",
    "ensemble_seeds": [
      0,
      42,
      3407,
      1,
      2,
      1234
    ]
  },
  "model": {
    "resnet": {
      "enabled": false
    },
    "gru": {
      "hidden_dim": 64
    },
    "tgc": {
      "graph_embed_dim": 16,
      "hidden_dim": 64,
      "embedding_init_std": 0.01
    },
    "factor_predictor": {
      "num_factors": 64
    },
    "batch_norm": {
      "eps": 0.00001,
      "momentum": 0.1,
      "affine": true,
      "track_running_stats": true
    }
  },
  "loss": {
    "prediction_objective": "mse",
    "lambda_orth": 0.01,
    "lambda_adv": 0.01,
    "lambda_gp": 0,
    "industry_prior_dir": "dataset/output/industry_prior_sw2021_monthly"
  },
  "adversarial": {
    "steps": 3,
    "epsilon": 0.01,
    "step_size": 0.005
  },
  "training": {
    "epochs": 20,
    "optimizer": {
      "learning_rate": 0.001,
      "weight_decay": 0.00001,
      "beta1": 0.9,
      "beta2": 0.999,
      "eps": 1e-8,
      "amsgrad": false
    }
  },
  "checkpoint": {
    "directory": "checkpoints/astgnn_D2_T12",
    "every_epochs": 1,
    "every_training_days": 100
  },
  "lightgbm": {
    "enabled": false,
    "objective": "regression",
    "boosting_type": "gbdt",
    "lookback_years": 1,
    "num_boost_round": 3,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "num_threads": 1,
    "verbosity": -1,
    "min_data_in_leaf": 0
  }
}
```

</details>

<details>
<summary>astgnn1_D3_T13 训练配置快照</summary>

```json
{
  "experiment": {
    "name": "astgnn1_D3_T13"
  },
  "data": {
    "data": "dataset/astgnn/D3/P1",
    "seq_len": 30,
    "num_features": 6,
    "training_years": 10,
    "target_start_offset": 1,
    "target_end_offset": 11,
    "winsorize_mad_multiplier": 7,
    "min_window_coverage": 0.8,
    "min_stocks_per_cross_section": 2,
    "window_fill": "forward",
    "window_normalization": "fully_preprocessed"
  },
  "rolling": {
    "first_prediction_year": 2018,
    "last_prediction_year": 2026
  },
  "runtime": {
    "device": "cuda:0",
    "ensemble_seeds": [
      0,
      42,
      3407,
      1,
      2,
      1234
    ]
  },
  "model": {
    "resnet": {
      "enabled": false
    },
    "gru": {
      "hidden_dim": 64
    },
    "tgc": {
      "graph_embed_dim": 16,
      "hidden_dim": 64,
      "embedding_init_std": 0.01
    },
    "factor_predictor": {
      "num_factors": 64
    },
    "batch_norm": {
      "eps": 0.00001,
      "momentum": 0.1,
      "affine": true,
      "track_running_stats": true
    }
  },
  "loss": {
    "prediction_objective": "mse",
    "lambda_orth": 0.01,
    "lambda_adv": 0.01,
    "lambda_gp": 0,
    "industry_prior_dir": "dataset/output/industry_prior_sw2021_monthly"
  },
  "adversarial": {
    "steps": 3,
    "epsilon": 0.01,
    "step_size": 0.005
  },
  "training": {
    "epochs": 20,
    "optimizer": {
      "learning_rate": 0.001,
      "weight_decay": 0.00001,
      "beta1": 0.9,
      "beta2": 0.999,
      "eps": 1e-8,
      "amsgrad": false
    }
  },
  "checkpoint": {
    "directory": "checkpoints/astgnn_D3_T13",
    "every_epochs": 1,
    "every_training_days": 100
  },
  "lightgbm": {
    "enabled": false,
    "objective": "regression",
    "boosting_type": "gbdt",
    "lookback_years": 1,
    "num_boost_round": 3,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "num_threads": 1,
    "verbosity": -1,
    "min_data_in_leaf": 0
  }
}
```

</details>
