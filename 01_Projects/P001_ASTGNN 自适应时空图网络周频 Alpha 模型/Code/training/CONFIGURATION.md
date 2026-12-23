# ASTGNN 运行配置

`training.train`、`training.test` 和 `training.ensemble` 均接受 `--config` 和可重复传入的 `--override`。优先级依次为入口默认值、基础配置、按参数顺序加载的覆盖配置、显式 CLI。列表整体替换。配置文件路径和配置内的相对数据路径都相对于当前工作目录。项目的训练配置使用 JSON，由 Python 标准库读取。旧 YAML 配置仍可通过 PyYAML 加载。

## 离线准备日样本与滚动切分

从 `Code` 目录运行。用现有带标签的大 Parquet 迁移 D1：

```powershell
python -m dataset.build_day_dataset --input-panel dataset/output/day_panel_2006_2026_labeled.parquet `
  --dataset-dir dataset/astgnn/D1/P1 --first-prediction-year 2017 --last-prediction-year 2026
```

从原始行情构建 D2 的示例：

```powershell
python -m dataset.build_day_dataset --source-root dataset/data --start-date 20100101 --end-date 20261117 `
  --dataset-dir dataset/astgnn/D2/P1 --first-prediction-year 2021 --last-prediction-year 2026
```

D2 入口先保存 `day_panel.parquet`，再导出 `samples/YYYYMMDD.parquet`。两个入口都可在导出时保存滚动切分，包含实际交易日、窗口合格行、训练期拟合参数及 LightGBM 因子日期。默认窗口 30 日，训练 10 年、验证 1 年，标签偏移为 1 和 11。

已有日样本可以用 `--existing-dataset <P1目录>` 重新生成切分。指定预测年份，并用 `--split-name` 给不同回看长度或预处理口径的清单命名。构建参数 `--training-years`、`--min-window-coverage`、`--window-normalization` 和 `--winsorize-mad-multiplier` 对应训练配置中同名的下划线字段。

训练直接读取已有数据和切分清单：

```powershell
python -m training.ensemble --config configs/training/baseline.json `
  --data dataset/astgnn/D1/P1 --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026.json `
  --output-dir outputs/astgnn_d1
```

配置中用 `data.data` 和 `data.split_plan` 指定这两个路径。训练使用 `rolling.first_prediction_year` 和 `rolling.last_prediction_year` 选择清单中的年份，固定年入口使用 `rolling.prediction_year`。单种子及固定年入口的预测文件用 `experiment.output` 指定。

以当前大 Parquet 为输入时，2026 预测段截至 2026-11-17。生成覆盖后续交易日的预测前，需要先更新行情。

每次实验使用独立的输出及 checkpoint 目录。运行记录和 checkpoint 会绑定数据清单、切分和文件校验值。旧大 Parquet 也可直接传给 `--data`，沿用原有面板读取方式。

## 训练产物目录

日志默认写入 `logs/training/<实验名>/main.log` 和 `seed_<种子>.log`，同一文件以 UTF-8 追加。实验名取生效配置的 `experiment.name`，缺省时使用预测文件名或集成输出目录名。

`training.train` 和 `training.test` 可以用 `--log-file` 指定种子日志文件，总日志写在该文件的同级目录。`training.ensemble` 可以用 `--log-dir` 一起指定总日志和种子日志所在的目录。集成检查点默认保存在 `--output-dir` 下的 `checkpoints/seed_<种子>/`，也可以用 `--checkpoint-dir` 指定独立位置。

集成续训使用原运行清单所在的 `--output-dir`，并用 `--checkpoint-dir` 指向迁移后的批次检查点目录。


## 历史行情覆盖率

`data.min_window_coverage` 默认是 0.8，可在配置中设为 0 到 1，设为 0 时关闭累计覆盖率限制。30 日窗口内至少 24 天的六个行情特征必须全部有限。整日无行情、某个特征缺失或非有限，以及窗口前端超出面板范围，均按该日缺失处理。每个交易日按股票筛选，两种填充方式都要求窗口首日完整。`data.window_fill` 默认为 `forward`，窗口内每个缺失特征使用该股票该特征最近的历史有效值。设为 `zero` 可显式选择标准化后填零。训练、验证、LightGBM 因子提取和预测都使用同一筛选规则。需要使用新检查点和新的冻结因子包重新开展实验。

## 窗口量纲调整

| `data.window_normalization` | 输入处理 |
| --- | --- |
| `standardized`（默认） | 使用训练期拟合的 MAD 截尾及标准化参数处理日行情，再组建窗口和填充缺失。 |
| `relative_to_end` | 先组建截至 T 日的原始窗口，价格五列除以本股 T 日收盘价，成交量除以本股 T 日成交量，再按 `data.window_fill` 填充缺失。T 日两个分母须有限且大于零，条件不满足时该股票退出当天截面。 |

方案 21 通过 `--override configs/training/ASTGNN-D1-T3/overrides/window_relative_to_end.json` 启用。使用 ensemble 时另传独立的 `--output-dir`。两组可共用日面板 Parquet，各自训练模型并导出因子。运行快照会记录模式，恢复 checkpoint 和 ensemble 时会校验它。比较方法见 [ASTGNN 实验方案](ASTGNN-D1-V2.md)。
