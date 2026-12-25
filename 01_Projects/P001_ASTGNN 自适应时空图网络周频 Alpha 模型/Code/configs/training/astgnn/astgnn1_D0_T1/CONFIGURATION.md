# ASTGNN 运行配置

## 数据与训练配置

| 配置 | 用途 |
| --- | --- |
| [configs/dataset/astgnn/D1.json](../../../dataset/astgnn/D1.json) | 记录数据版本和期号、源面板、日样本目录、特征顺序、窗口长度、标签偏移及默认滚动参数。`run.py` 通过 `--dataset-config` 读取，缺省使用 D1。 |
| [configs/training/astgnn/](../) | 记录实验名、预测年份、设备、种子、网络、损失、训练轮数和 LightGBM 参数。`run.py train` 和 `all` 用 `--config` 选基础配置。 |

配置优先级从低到高为入口默认值、基础配置、按命令顺序加载的各份 `--override`、显式 CLI 参数。列表整体替换。当前训练配置使用 JSON，原有 YAML 配置仍可通过 PyYAML 加载。`run.py` 将相对路径按 `Code/` 解析，直接调用底层模块时以当前工作目录为准。

`run.py` 用数据配置确定日样本目录，用匹配的滚动切分覆盖训练配置里的 `data.data` 和 `data.split_plan`。`--output` 是本次实验的目录，优先于训练配置里指定的输出路径。两处均未指定时，新批次写入 `results/astgnn/<实验名>/<批次>/`。

## 日样本与滚动切分

`run.py build` 使用数据配置的 `rolling` 参数。`run.py all` 使用合并后的实际训练设置检查样本和切分。`run.py train` 读取已经准备好的数据，缺少匹配切分时提示先执行 `build` 或 `all`。

- 样本目录包含 `manifest.json` 和 `samples/YYYYMMDD.parquet`。现有样本的窗口、特征顺序和标签偏移须与数据配置一致。改变这些定义时使用独立的数据目录。
- 切分保存在 `splits/`。复用要求清单绑定同一份样本 manifest、覆盖所需预测年份，并匹配 `training_years`、`min_window_coverage`、`window_normalization`、`winsorize_mad_multiplier`。`all` 可以保留现有日样本并按新设置补建切分。
- 切分保存实际交易日、窗口合格行、训练期拟合的统计量和 LightGBM 因子起始位置。默认窗口 30 日，训练 10 年、验证 1 年，标签偏移为 1 和 11。

例如，使用 T1 的 2018 年配置和方案 21 进行一次对照。样本规格相同，`all` 会匹配相对量纲设置对应的切分。

```powershell
python -B run.py all --config configs/training/astgnn/baseline_local.json `
  --override configs/training/astgnn/astgnn1_D0_T1/overrides/window_relative_to_end.json `
  --output outputs/astgnn_relative_2018
```

## 底层建库与训练

从 `Code/` 运行。可直接用已有的带标签面板准备 D1 样本和切分。

```powershell
python -m dataset.build_day_dataset --input-panel dataset/output/day_panel_2006_2026_labeled.parquet `
  --dataset-dir dataset/astgnn/D1/P1 --first-prediction-year 2017 --last-prediction-year 2026
```

从原始行情构建 D2 时，数据根目录包含 `LX_STK_BASIC_DAILY/` 和 `LX_STK_POOL_BASIC/advanceWholeMarketNew.parquet`。构建器先保存 `day_panel.parquet`，再导出逐日样本。

```powershell
python -m dataset.build_day_dataset --source-root dataset/data --start-date 20100101 --end-date 20261117 `
  --dataset-dir dataset/astgnn/D2/P1 --first-prediction-year 2021 --last-prediction-year 2026
```

已有日样本时，可以用 `--existing-dataset <数据期目录>` 单独生成切分，传入预测年份，并用 `--split-name` 指定新清单的名称。构建参数 `--training-years`、`--min-window-coverage`、`--window-normalization` 和 `--winsorize-mad-multiplier` 对应训练配置中的同名下划线字段。

下面的底层集成入口会在同一次运行中训练并打分。

```powershell
python -m training.ensemble --config configs/training/astgnn/baseline.json `
  --data dataset/astgnn/D1/P1 --split-plan dataset/astgnn/D1/P1/splits/rolling_2017_2026.json `
  --output-dir outputs/astgnn_d1_direct
```

底层入口可以用配置字段 `data.data`、`data.split_plan` 指定数据和切分。`rolling.first_prediction_year` 和 `rolling.last_prediction_year` 选择滚动年份，`training.test` 使用 `rolling.prediction_year` 指定单年。单种子和固定年度入口的预测文件可用 `experiment.output` 指定，集成目录可用 `experiment.output_dir` 指定。

已有的大 Parquet 也可直接传给底层入口的 `--data`，并指定预测年份。项目现有面板的 2026 年预测覆盖至 2026-11-17。导出冻结因子和四卡六种子的命令见 [实验方案](astgnn_D0_T1.md)。

## 训练产物、续训和日志

`run.py train` 将年度模型写入 `models/<预测年>/seed_<种子>.pt`。每组状态包含最佳 ASTGNN 权重、窗口预处理统计量、训练证券映射和 LightGBM 模型。`resolved_config.json` 保存生效配置及数据指纹，全部模型保存后写出 `run.json`。

训练中断时，使用相同的配置和输出路径执行 `train --resume`。已校验的模型直接复用，未完成的训练组可加载 `checkpoints/` 中的状态。如果已有 `run.json`，可直接执行 `predict`。已有预测文件时，用 `replay` 按日期、证券、验证年和预测年核对键及分数，数值比较使用 `rtol=1e-6` 和 `atol=1e-8`。

日志追加到 `logs/training/<实验名>/main.log` 和 `seed_<种子>.log`。`run.py train` 和 `all` 可用 `--log-dir` 指定目录，`predict` 和 `replay` 从 `run.json` 读取该位置。直接运行 `training.train` 或 `training.test` 时，可用 `--log-file` 指定种子日志，总日志写在同级目录。直接运行 `training.ensemble` 时用 `--log-dir` 指定总日志和种子日志目录。

直接运行集成时，检查点默认放在 `--output-dir` 下的 `checkpoints/seed_<种子>/`。可以用 `--checkpoint-dir` 改其位置。续训时沿用原 `--output-dir`、检查点路径和运行配置，由 `ensemble_run.json` 核对数据、切分和种子设置。

## 历史行情覆盖率

`data.min_window_coverage` 默认是 0.8。30 日窗口内至少 24 天的六个行情特征必须全部有限。整日无行情、缺失或非有限特征、窗口前端超出面板范围都按该日缺失处理。值设为 0 时关闭累计覆盖率限制，窗口首日仍须完整。

`data.window_fill` 默认是 `forward`，各特征沿用同一只股票该特征最近的历史有效值。设为 `zero` 时采用零填充。训练、验证、LightGBM 因子提取和预测都使用同一行筛选规则。比较不同设置时使用独立的运行目录、检查点和因子包。

## 窗口量纲调整

| `data.window_normalization` | 输入处理 |
| --- | --- |
| `standardized`（默认） | 用训练期拟合的 MAD 截尾及标准化参数处理日行情，再处理窗口中的缺失值。 |
| `relative_to_end` | 价格五列除以本股 T 日收盘价，成交量除以本股 T 日成交量，再按 `data.window_fill` 填充缺失。T 日两个分母须有限且大于零，条件不满足时该股票退出当天截面。 |

用 [方案 21 覆盖](overrides/window_relative_to_end.json) 启用相对量纲。两种设置可以复用 D1 日样本，各自使用匹配的切分及独立的模型产物。
