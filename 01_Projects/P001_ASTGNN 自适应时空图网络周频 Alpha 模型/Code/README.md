# ASTGNN 日频滚动预测

从日行情和每日股票池构建数据，通过 ASTGNN 提取因子，再用 LightGBM 生成逐日、逐股分数。集成入口用三个主种子独立训练，并平均最终分数。

## 环境与输入

在服务器上的 `Code` 目录运行命令。建议使用 Python 3.10 独立环境，安装与服务器驱动匹配的 CUDA 版 PyTorch，以及：

```powershell
python -m pip install numpy pandas pyarrow tqdm lightgbm
python -c "import torch, pandas, pyarrow, tqdm, lightgbm; print(torch.cuda.is_available())"
```

使用 `--device cuda` 时，上述检查应输出 `True`。仓库现有的 `requirements.txt` 和 `environment.yml` 是 Windows 环境快照，包含本地路径或 Windows 专用包，以及 CPU 版 PyTorch，不适合直接用于 Linux GPU 环境。

`--source-root` 下应有：

```text
dataset/data/
├── LX_STK_BASIC_DAILY/
└── LX_STK_POOL_BASIC/
    └── advanceWholeMarketNew.parquet
```

构建器保留正常交易记录（`tradeStatus == 1`），生成六列日行情特征（high、open、low、close、vwap、volume）与逐行对齐的每日股票池。构建器不拟合预处理参数。

## 先准备数据，再运行滚动训练

从 `Code` 目录运行。以下命令从现有带标签的大 Parquet 导出 D1 日样本，并保存预测 2017–2026 年所需的滚动切分：

```powershell
python -m dataset.build_day_dataset `
    --input-panel dataset/output/day_panel_2006_2026_labeled.parquet `
    --dataset-dir dataset/astgnn/D1/P1 `
    --first-prediction-year 2017 --last-prediction-year 2026
```

训练和集成直接读取已经准备好的日样本和切分清单：

```powershell
python -m training.ensemble --config configs/training/baseline.json `
    --data dataset/astgnn/D1/P1 `
    --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026.json `
    --output-dir outputs/ensemble_2017_2026
```

从原始行情构建新版本时，将构建命令的 `--input-panel` 换为 `--source-root`、`--start-date` 和 `--end-date`，并为 `--dataset-dir` 指定新目录。构建器会先保留带标签的 `day_panel.parquet`，再生成日样本与切分清单。详见 [运行配置](training/CONFIGURATION.md)。

## 兼容大 Parquet 的训练入口

训练、测试和集成仍可通过 `--data` 读取已有的大 Parquet。以下命令单独构建一份旧式面板。

```powershell
python -m dataset.build_day_dataset --source-root dataset/data --start-date 20060101 --end-date 20261117 --output dataset/output/day_panel_2006_2026_labeled.parquet
```

```
python -u -m training.train `
  --data dataset/output/day_panel_2006_2026_labeled.parquet `
  --first-prediction-year 2017 `
  --last-prediction-year 2026 `
  --seed 3407 `
  --lambda-gp 0 `
  --device cuda `
  --epochs 20 `
  --checkpoint-dir dataset/output/checkpoints_parquet_seed3407_no_gp_2017_2026 `
  --log-file dataset/output/parquet_seed3407_no_gp_2017_2026.log `
  --output dataset/output/predict_from_day_panel.parquet

```

两个示例均生成 2017–2026 年结果。现有面板的 2026 年预测覆盖至 2026-11-17。输入日期范围需要覆盖最早预测年的前十年及上一验证年。

已有由构建器写出的无标签 Parquet 可以直接补标签：

```powershell
python -m dataset.build_day_dataset --input-panel dataset/output/day_panel_2006_2026.parquet --output dataset/output/day_panel_2006_2026_labeled.parquet
```

面板的 `target_return` 存储收益率，默认按全市场交易日序列计算 T+11 收盘价 / T+1 收盘价 − 1。缺少端点或收益率无效时保留空值。使用其他标签跨度时，在构建器和训练配置中指定一致的偏移。

## 数据与训练流程

1. 数据构建入口生成日样本和切分清单。集成各个种子读取同一份清单和日文件。旧式大面板在并行训练时通过内存映射共享。
2. 每个预测年独立训练。默认取前十个自然年，例如预测 2018 年用 2008–2017 年；预处理统计量只在训练期拟合，标签终点跨入预测年的样本不参加训练。
3. 每个样本使用截至当天的最近 30 个交易日特征。训练从面板读取预先计算的收益率标签。每日股票池确定当日训练和预测截面。
4. 日频入口关闭 ResNet。模型使用单路 GRU 的末步隐藏状态，再经自适应图卷积提取 64 个因子。训练损失包含预测误差、因子正交惩罚与对抗预测误差。
5. 冻结 ASTGNN，用训练期末段（默认最近一年）的因子和标签拟合 LightGBM；预测年按交易日生成分数。打分使用当天行情，不是开盘前可用的分数。
6. 主种子为 `0`、`47`、`427`。各进程独立初始化，GRU 不单独设种子，LightGBM 使用当次主种子。相同种子不保证跨硬件和依赖版本逐位复现。

## 输出与恢复

| 文件 | 内容 |
| --- | --- |
| `predict1.parquet`、`predict2.parquet`、`predict3.parquet` | 对应种子 0、47、427 的分数 |
| `predict.parquet` | 三次分数按键对齐后等权平均 |
| `day_panel.parquet` | 从源行情构建日样本时保留在数据期目录内的带标签面板 |
| `seed_*.log`、`checkpoints/seed_*/` | 按种子隔离的训练日志及按种子、年份保存的检查点 |

多 GPU 服务器可以追加 `--seed-devices cuda:0 cuda:1 cuda:2`，按配置顺序分配设备。不指定时所有进程都使用 `--device`，会争用同一 GPU 和主机内存；单卡或内存紧张时建议追加 `--workers 1`。并行度不改变结果文件与种子的对应关系，也可以在续跑时调整。

预测列为 `date`、`stock_id`、`validation_year`、`C`；`C` 是 LightGBM 分数。集成要求三份预测的键唯一且完全一致，不按文件行序直接平均。

首次运行使用新输出目录。中断后先确认原进程已停止，再用原命令、原输出目录和相同配置追加 `--resume`。程序复用已校验的数据、切分和已完成的种子结果；未完成的种子按年份加载检查点，从最后保存的训练位置继续。已训完但尚未写出种子结果的年份会重新生成预测，不会重训已保存的轮次。恢复时会重新校验输入。

集成续训使用 `ensemble_run.json` 校验运行参数和输入指纹。切换数据版本或切分清单时使用新的输出目录。

## 运行日志

建库和训练共用 [utils/logger.py](utils/logger.py)。日志以 UTF-8 追加写入，格式为 `时间 - 级别 - 模块名 - 正文`。每次调用会记录开始、完成或失败及耗时。

| 环节 | 从 Code 目录查看 |
| --- | --- |
| 构建 D1 日样本或滚动切分 | `logs/dataset/astgnn/D1/P1/YYYYMMDD.log`，文件名是运行日 |
| 训练及集成进度 | `logs/training/<实验名>/main.log` |
| 单个种子的轮次、选模和打分明细 | `logs/training/<实验名>/seed_<seed>.log` |

训练目录使用生效配置中的 `experiment.name`，缺省时使用预测文件名或集成输出目录名。建库或单种子训练可用 `--log-file` 指定日志文件，单种子总日志写在该文件同目录下。集成可用 `--log-dir` 指定总日志和种子日志目录。续训时用相同路径查看历次记录。

## 配置与代码入口

| 位置 | 负责内容 |
| --- | --- |
| `config.py` | 主要默认超参数：窗口、标签、模型维度、预处理、优化器、epoch、检查点频率、对抗训练和 LightGBM |
| `training/ensemble.py` | 读取准备好的数据，按配置训练各随机种子并汇总；路径、日期、预测年度、设备和轮数由 CLI 指定 |
| `dataset/build_day_dataset.py` | 原始行情、日样本和滚动切分的独立构建入口 |
| `dataset/day.py`、`dataset/preprocessing.py` | 面板、窗口、标签和训练期预处理 |
| `models/astgnn.py`、`modules/`、`layers/` | 模型组装、单路 GRU、自适应图卷积、因子预测和可选 ResNet |
| `training/train.py`、`training/test.py` | 单种子滚动训练和指定年度训练 |
| `training/lgbols.py`、`training/loss.py`、`ops/ifgsm.py` | LightGBM 拟合、损失和对抗扰动 |

集成种子在 `config.py` 的 `ensemble_seeds` 中配置；`random_seed=42` 是单种子入口的默认值，可用 `--seed` 覆盖。GRU 不再配置独立种子。日频入口显式关闭 ResNet，不采用配置中的 `use_resnet=True` 默认值。

其余入口可用 `python -m dataset.build_day_dataset --help`、`python -m training.train --help` 和 `python -m training.test --help` 查看参数。
