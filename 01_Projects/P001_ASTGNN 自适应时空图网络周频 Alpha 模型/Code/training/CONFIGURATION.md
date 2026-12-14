# ASTGNN 运行配置

`training.train`、`training.test` 和 `training.ensemble` 均接受 `--config` 和可重复传入的 `--override`。优先级依次为入口默认值、基础配置、按参数顺序加载的覆盖配置、显式 CLI。列表整体替换。YAML 路径和配置内的相对数据路径都相对于当前工作目录。使用 YAML 时需要 PyYAML，项目的 Conda 环境已声明此依赖。

从 `Code` 目录启动 ensemble 的示例：

```powershell
python -m training.ensemble --config training/configs/baseline.yaml `
  --override training/configs/threads_4.yaml `
  --source-root E:/dzrh/raw --start-date 20060101 --end-date 20251231
```

示例日期和 CUDA 设备需要与实际数据及环境匹配。单种子入口用 `experiment.output`、`data.data` 和 `data.mask` 指定输出文件、行情 CSV 和股票池 CSV。固定年入口用 `rolling.prediction_year`。可通过旧 CLI 提供或覆盖这些参数。阶段 A 可用字段见 [run_config.py](run_config.py) 中的 `FIELDS`。尚未实现的性能后端或模型结构选项会报错。

单种子入口在输出文件旁写入 `<输出文件>.resolved_config.json`。ensemble 在输出目录保存 `resolved_config.json` 及各已运行种子的快照。快照含模型配置、运行参数、设备、PyTorch 版本和实际使用的行情与股票池 CSV 的 SHA-256。各实验使用独立输出及 checkpoint 目录，恢复原运行时使用原路径。

新 checkpoint 恢复会比较模型配置和输入内容指纹，并沿用年度、股票集合及划分校验。旧 checkpoint 缺少指纹，可走兼容恢复路径并发出警告。旧 ensemble 运行若缺少 CSV 内容指纹，会重新生成预测并发出警告。这里记录的是模型实际读取的面板 CSV，ensemble 恢复沿用原运行目录中的 CSV。


## 历史行情覆盖率

`data.min_window_coverage` 默认是 0.8，可在 YAML 中设为 0 到 1，设为 0 时关闭累计覆盖率限制。30 日窗口内至少 24 天的六个行情特征必须全部有限。整日无行情、某个特征缺失或非有限，以及窗口前端超出面板范围，均按该日缺失处理。每个交易日按股票筛选，两种填充方式都要求窗口首日完整。`data.window_fill` 默认为 `forward`，窗口内每个缺失特征使用该股票该特征最近的历史有效值。设为 `zero` 可显式选择标准化后填零。训练、验证、LightGBM 因子提取和预测都使用同一筛选规则。需要使用新检查点和新的冻结因子包重新开展实验。
