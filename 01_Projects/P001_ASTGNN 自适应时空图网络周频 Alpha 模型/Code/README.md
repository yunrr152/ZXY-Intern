# ASTGNN 日频滚动训练与预测

模型按决策日构建股票截面，用 GRU 和自适应图卷积提取因子。T1 用 LightGBM 出分，T2 直接使用 ASTGNN 的分数。以下命令在项目的 `Code/` 目录用 PowerShell 执行。

## 一、环境

激活已有的 `astgnn` 环境。新环境可按 [requirements.txt](requirements.txt) 安装依赖，其中记录了 Windows x64、Python 3.10.22 和 CUDA 12.1 的实测版本组合。使用 GPU 前检查 PyTorch 是否识别 CUDA。

```powershell
conda activate astgnn
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```


## 二、日样本与滚动切分

[D1 数据配置](configs/dataset/astgnn/D1.json) 定义 `dataset/astgnn/D1/P1`。日样本从带标签的大 Parquet 导出，按决策日保存为 `samples/YYYYMMDD.parquet`。已有 `manifest.json` 和日样本时，直接生成新版切分。

```powershell
python -B -m dataset.build_day_dataset `
  --existing-dataset dataset/astgnn/D1/P1 `
  --first-prediction-year 2017 `
  --last-prediction-year 2026
```

清单写入 `dataset/astgnn/D1/P1/splits/rolling_2017_2026.json`。遇到规则或配置不同的同名清单时，新文件加短哈希后缀以保留旧文件。清单记录各轮使用的决策日，配套的 `rows-<哈希>.parquet` 记录各日通过 X 检查的股票行号。建库日志按运行日期写入 `logs/dataset/astgnn/D1/P1/YYYYMMDD.log`。

本地尚无日样本时，运行 `python -B run.py build --dataset-config configs/dataset/astgnn/D1.json`，从数据配置指定的大 Parquet 准备日样本和切分。

### 日期和标签口径

- **T 是决策日**，决定读取哪份日样本。D1 的 X 包含截至 T 的 30 个交易日，使用 `high`、`open`、`low`、`close`、`vwap`、`volume` 六列量价。决策日股票来自 `advanceWholeMarketNew`，窗口首日须完整，默认至少 24 天的六列特征全部有效。
- **B = T+1 是开仓日**，B 所在年份决定阶段归属。每轮用 10 个开仓年训练、随后 1 年验证、再随后 1 年预测。训练从本轮训练首年第 30 个交易日开始决策。验证和预测沿用已有历史窗口。
- **S = T+11 是卖出日**，收益为 `closeA[S] / closeA[B] - 1`。训练和验证只使用到期日不晚于各自监督截止日的有效收益，跨界标签做 purge。预测按有效 X 出分，可以覆盖当前行情末日。事后评价按 T 和证券代码匹配到期收益。

2018 年预测首个 T 是 **2017-12-29**，在 **2018-01-02** 开仓。因此输出记录的 `date` 是 `2017-12-29`，`prediction_year` 是 `2018`。

## 三、本地尝试

先用 T1 跑 **2018 年、种子 3407、1 个 epoch**。以下使用本机已核对的新版 D1/P1 清单。在其他机器运行时，`$split` 以实际建库日志中的路径为准。

```powershell
$split = "dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json"
$batch = Get-Date -Format yyyyMMdd_HHmmss_fff
$run = "results/astgnn/astgnn1_D1_T1/$($batch)_single"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T1/astgnn1_D1_T1.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan $split `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --log-dir "logs/training/astgnn/astgnn1_D1_T1/$batch" `
  --output-dir $run
```

当前 T1 配置已指定起始预测年 2018 和设备 `cuda:0`。命令把结束年也设为 2018，并显式覆盖轮数和种子。这个底层入口一次完成训练、出分和汇总，结果写到 `$run/predict.parquet`。

### T2 单种子

T2 配置关闭 LightGBM。以下沿用快速开始中的 `$split`，同样跑 2018 年、种子 3407、1 个 epoch。

```powershell
$batch = Get-Date -Format yyyyMMdd_HHmmss_fff
$run = "results/astgnn/astgnn1_D1_T2/$($batch)_2018_single"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T2/astgnn1_D1_T2.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan $split `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 3407 `
  --workers 1 `
  --log-dir "logs/training/astgnn/astgnn1_D1_T2/$batch" `
  --output-dir $run
```

### T1 双种子同卡并行

`--workers 2` 启动两个进程，均继承 T1 配置的 `cuda:0`。单种子文件的编号与 `--seeds` 的顺序对应。

```powershell
$batch = Get-Date -Format yyyyMMdd_HHmmss_fff

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T1/astgnn1_D1_T1.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan $split `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 0 47 `
  --workers 2 `
  --log-dir "logs/training/astgnn/astgnn1_D1_T1/$batch" `
  --output-dir "results/astgnn/astgnn1_D1_T1/$($batch)_2018_two_seeds"
```

### T2 双种子同卡并行

```powershell
$batch = "$(Get-Date -Format yyyyMMdd_HHmmss_fff)_dual"

python -B -m training.ensemble `
  --config configs/training/astgnn/astgnn1_D1_T2/astgnn1_D1_T2.json `
  --data dataset/astgnn/D1/P1 `
  --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026_a64a2a5ca86e.json `
  --last-prediction-year 2018 `
  --epochs 1 `
  --seeds 0 47 `
  --workers 2 `
  --output-dir "results/astgnn/astgnn1_D1_T2/$batch" `
  --log-dir "logs/training/astgnn/astgnn1_D1_T2/$batch" `
  --perf-dir "logs/performance/astgnn/astgnn1_D1_T2/$batch" #性能检测
```
# 四、## 正式滚动训练

T1 和 T2 分别运行，使用相同的 D1/P1 数据、滚动切分和训练预算。预测年度为 **2018–2026**，种子为 `0`、`42`、`3407`、`1`、`2`、`1234`，每个预测年度、每个种子训练 **20 轮**。T1 和 T2 各有 **54 组**训练任务。

在有 **4 张可见 CUDA GPU** 的服务器上，从 `Code/` 目录运行。两套实验分别加载自己的主配置，再用 [server_six_seeds.json](configs/training/astgnn/server_six_seeds.json) 启用四卡六进程训练：

| GPU | 分配的种子 |
|---|---|
| `cuda:0` | `0`、`2` |
| `cuda:1` | `42`、`1234` |
| `cuda:2` | `3407` |
| `cuda:3` | `1` |

`run.py all` 检查并复用匹配的日样本和滚动切分，必要时补建，然后训练模型并在独立进程中生成预测。每段命令会保存一份批次覆盖配置，用于指定实验名和资源采样目录。训练和预测沿用服务器模式的设备分配。

### T1 正式训练

T1 使用 ASTGNN 提取因子，再由 LightGBM 生成逐日逐股分数。六个种子的分数按预测键对齐后等权平均。

```powershell
$experiment = "astgnn1_D1_T1"
$batch = Get-Date -Format yyyyMMdd_HHmmss_fff
$run = "results/astgnn/$experiment/$batch"
$logDir = "logs/training/astgnn/$experiment/$batch"

New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$override = Join-Path $logDir "run-override.json"
@{
    experiment = @{ name = $experiment }
    profiling  = @{ directory = "logs/performance/astgnn/$experiment/$batch" }
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $override -Encoding utf8

python -B run.py all --ensemble `
  --dataset-config configs/dataset/astgnn/D1.json `
  --config configs/training/astgnn/astgnn1_D1_T1/astgnn1_D1_T1.json `
  --override configs/training/astgnn/server_six_seeds.json `
  --override $override `
  --output $run `
  --log-dir $logDir
```

### T2 正式训练

T2 关闭 LightGBM，由 ASTGNN 直接生成逐日逐股分数。六个种子的分数同样按预测键对齐后等权平均。

```powershell
$experiment = "astgnn1_D1_T2"
$batch = Get-Date -Format yyyyMMdd_HHmmss_fff
$run = "results/astgnn/$experiment/$batch"
$logDir = "logs/training/astgnn/$experiment/$batch"

New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$override = Join-Path $logDir "run-override.json"
@{
    experiment = @{ name = $experiment }
    profiling  = @{ directory = "logs/performance/astgnn/$experiment/$batch" }
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $override -Encoding utf8

python -B run.py all --ensemble `
  --dataset-config configs/dataset/astgnn/D1.json `
  --config configs/training/astgnn/astgnn1_D1_T2/astgnn1_D1_T2.json `
  --override configs/training/astgnn/server_six_seeds.json `
  --override $override `
  --output $run `
  --log-dir $logDir
```

### 产物与复核

- `results/astgnn/<实验>/<批次>/` 保存 `run.json`、`resolved_config.json`、模型、断点和最终的 `predict.parquet`。
- `logs/training/astgnn/<实验>/<批次>/` 保存主日志、各个种子的日志和本次运行覆盖配置。
- `logs/performance/astgnn/<实验>/<批次>/` 保存训练资源采样。`resource_usage.csv` 记录整卡显存占用和 GPU 利用率，各个种子的 `cuda_memory.csv` 记录该训练进程的 PyTorch 显存峰值。

预测完成后，将 `$run` 设为要复核的批次目录，再运行：

```powershell
python -B run.py replay --output $run
```

`replay` 按 `run.json` 中保存的设备分配重新计算分数，并与已有的 `predict.parquet` 比对。

## 分步执行、恢复和回放

| 入口 | 用途 |
| --- | --- |
| `run.py build` | 准备或复用日样本和切分。 |
| `run.py train` | 使用现有日样本和切分保存年度模型。确认模型已落盘后，自动写出 `run.json`。 |
| `run.py predict` | 从 `run.json` 读取年份、种子、设备和日志位置，再从 `resolved_config.json` 定位本次运行的数据、切分和配置，加载保存的模型出分。 |
| `run.py all` | 在同一次调用中准备或复用数据、训练并预测。 |
| `run.py replay` | 对分步运行已有的 `predict.parquet` 重算预测并比对分数。 |
| `training.ensemble` | 底层入口，在同一次调用中训练、出分和集成。也可用 `--seeds` 只跑一个种子。 |

训练中断时，用原命令、配置和输出目录加 `--resume`。分步运行已有 `run.json` 时可直接执行 `predict`，已有预测文件时可执行 `python -B run.py replay --output $run`。每个新批次使用独立目录，续训时显式传入原批次路径。

## 五、结果与日志

| 文件 | 内容 |
| --- | --- |
| `predict.parquet` | 最终分数。多种子按 `date`、`stock_id`、`validation_year`、`prediction_year` 对齐后，对 `C` 等权平均。 |
| `predict1.parquet`、`predict2.parquet` | 直接运行集成入口时保存的各个种子分数，编号对应种子顺序。 |
| `resolved_config.json` | 本次实际使用的配置、数据和切分路径及输入指纹。 |
| `models/<预测年>/seed_<种子>.pt` | 分步训练保存的年度模型，含最佳 ASTGNN 权重、预处理参数和证券映射。T1 还保存 LightGBM。 |
| `checkpoints/` | 续训状态。集成模式按种子分目录。 |

省略 `--output`（集成入口为 `--output-dir`），且配置未指定输出路径时，新训练会在 `results/astgnn/<实验名>/<批次>/` 建立批次目录。例如：

```powershell
python -B run.py train --config configs/training/astgnn/astgnn1_D1_T2/astgnn1_D1_T2.json
```

训练总日志为 `main.log`，种子日志为 `seed_<种子>.log`。批次目录位于 `results/astgnn/` 下时，默认日志沿用其模型名和批次名，写入 `logs/training/astgnn/<实验名>/<批次>/`。自选输出目录位于该结构之外时，默认日志写入 `logs/training/astgnn/<实验名>/`。可用 `--log-dir`（直接调用 `training.train` 时为 `--log-file`）指定日志位置。

**详细性能与资源采样默认关闭。** 要采样显存、资源占用和阶段耗时，可给 `training.train` 或 `training.ensemble` 加 `--perf-dir "logs/performance/astgnn/<实验名>/$batch"`。性能目录含 `performance_summary.md`、`resource_peaks.json`、`cuda_memory.csv` 和 `stage_timing.csv`。

## 2018 年验收基准

当前 D1/P1 快照下，T1 单种子、T2 单种子和 T1 双种子均输出 **243 个决策日、745,805 条有限分数**，首尾 T 为 **2017-12-29** 和 **2018-12-27**。三组日期和证券代码一致，双种子集成分数逐行等于两个种子的平均值。

本机 RTX 3050 4 GB 的实跑耗时为 T1 单种子约 6 分 18 秒、T2 单种子约 5 分 35 秒、T1 双种子同卡约 18 分 26 秒。双种子的同种子顺序计时尚未实测。T2 性能报告记录 PyTorch 张量峰值约 761 MiB，整卡采样峰值约 3,971 MiB。

其他配置项、直接读取大 Parquet 和多卡示例见 [运行配置](configs/training/astgnn/astgnn1_D0_T1/CONFIGURATION.md) 和 [实验方案](configs/training/astgnn/astgnn1_D0_T1/astgnn_D0_T1.md)。
