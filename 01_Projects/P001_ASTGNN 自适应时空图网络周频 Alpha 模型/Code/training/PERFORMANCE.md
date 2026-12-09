# ASTGNN 性能测试手册

## 本机环境与准备

本机检测到一张 NVIDIA GeForce RTX 3050 Laptop GPU（4 GB），PyTorch 2.5.1+cu121 可用。现有 astgnn 环境默认 PyTorch 计算线程数为 14，缺少资源监控依赖 psutil。以下命令在同一个 PowerShell 会话中执行。先跑 240 日预检和监控开销对照，再决定是否运行完整基准。单卡多种子竞争放在最后。

```powershell
Set-Location -LiteralPath 'D:\GitHub\ZXY-intern\ZXY-Intern\01_Projects\P001_ASTGNN 自适应时空图网络周频 Alpha 模型\Code'
. 'D:\andaconda\andaconda3\shell\condabin\conda-hook.ps1'
conda activate astgnn
python -m pip install psutil
python -B -c "import torch, psutil, lightgbm, pyarrow; print(torch.__version__, torch.cuda.is_available(), torch.get_num_threads())"
nvidia-smi -L

$benchmarkRoot = Join-Path 'E:\dzrh' ('astgnn-perf-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$features = (Resolve-Path -LiteralPath 'dataset\output\day_features_2006_2026.csv').Path
$mask = (Resolve-Path -LiteralPath 'dataset\output\day_pool_mask_2006_2026.csv').Path
function Invoke-AstgnnSingle {
    param(
        [string]$Name,
        [int]$FirstYear,
        [int]$LastYear,
        [int]$Epochs,
        [string[]]$Extra = @(),
        [switch]$NoMonitor
    )
    $resultDir = Join-Path $benchmarkRoot $Name
    if (Test-Path -LiteralPath $resultDir) { throw "Directory exists: $resultDir" }
    New-Item -ItemType Directory -Path $resultDir -ErrorAction Stop | Out-Null
    $monitorArgs = @()
    if (-not $NoMonitor) { $monitorArgs = @('--perf-dir',(Join-Path $resultDir 'perf')) }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    python -B -u -m training.train --data $features --mask $mask --device cuda:0 --seed 3407 --epochs $Epochs --first-prediction-year $FirstYear --last-prediction-year $LastYear --checkpoint-dir (Join-Path $resultDir 'checkpoints') --log-file (Join-Path $resultDir 'training.log') --output (Join-Path $resultDir 'predict.parquet') @monitorArgs @Extra
    $exitCode = $LASTEXITCODE
    $timer.Stop()
    [pscustomobject]@{ seconds = $timer.Elapsed.TotalSeconds; exit_code = $exitCode } |
        ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $resultDir 'wall.json')
    if ($exitCode -ne 0) { throw "ASTGNN run failed: $resultDir" }
}
```

### 0. 240 日预检与监控开销

```powershell
$shortRun = @('--perf-max-days','240')
Invoke-AstgnnSingle -Name '00-preflight-on' -FirstYear 2017 -LastYear 2017 -Epochs 1 -Extra $shortRun
Invoke-AstgnnSingle -Name '00-preflight-off' -FirstYear 2017 -LastYear 2017 -Epochs 1 -Extra $shortRun -NoMonitor

foreach ($name in '00-preflight-on','00-preflight-off') {
    $dir = Join-Path $benchmarkRoot $name
    Get-Content (Join-Path $dir 'wall.json')
    Select-String -LiteralPath (Join-Path $dir 'training.log') -Pattern 'Short run:'
}
```

两组均用种子 3407、同一张 GPU、默认线程数和相同的前 240 个训练交易日偏移，保留偏移 100、200 的心跳 checkpoint。核对日志的 days 和 updates 一致后，以训练循环的 training_loop_seconds 计算监控开销百分比，即（开启秒数 ÷ 关闭秒数 − 1）× 100。wall.json 记录外部整个 Python 进程时间，可同法计算端到端开销。两个结果都保留，文件页缓存和温度可能影响短跑，差异接近波动时用新目录反序复测。

开启组检查 single 目录中的阶段、epoch、样本、资源 CSV 与 summary，确认出现 GPU 行、CUDA 事件时间及显存峰值。关闭组保留启动计时和训练日志。两组均在短跑边界退出，最终预测文件在完整运行后生成。初步 GPU 容量与吞吐量合格后，再跑阶段 1。

### 1. 单种子基准

```powershell
Invoke-AstgnnSingle -Name '01-baseline' -FirstYear 2017 -LastYear 2018 -Epochs 3
```

2017 使用 2006–2015 训练、2016 验证。2018 使用 2007–2016 训练、2017 验证。保留原始十年滚动窗口和线程默认值。每年比较 epoch 1 与 epoch 2、3，同时对比年度切换及验证、因子、树和输出开销。首次运行的 Windows 文件缓存状态可能与后续运行不同。

### 2. 按股票截面规模采样 Profiler

以下代码从完整基准第 1 轮的有效步骤，按股票数分布的约 P10、P50、P90 选择小、中、大截面。每类只追踪一个交易日，在第 1 轮和第 2 轮各运行一次。避开轮内 checkpoint，使用同一偏移比较冷、热缓存。已有完整基准的样本时，按需运行其中几组。

```powershell
$baselinePerf = Join-Path $benchmarkRoot '01-baseline\perf'
$baselineSession = Get-ChildItem -LiteralPath $baselinePerf -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
$profileCandidates = @(Import-Csv (Join-Path $baselineSession.FullName 'single\module_timing.csv') |
    Where-Object { $_.name -eq 'clean_forward' -and $_.year -eq '2017' -and $_.epoch -eq '1' -and
        [int]$_.offset -gt 0 -and (([int]$_.offset + 1) % 100 -ne 0) } |
    Sort-Object { [int]$_.stocks })
if ($profileCandidates.Count -lt 3) { throw '完整基准中需要至少三个有效采样截面。' }
$cases = [ordered]@{ small = 0.10; medium = 0.50; large = 0.90 }
foreach ($key in $cases.Keys) {
    $row = $profileCandidates[[int][Math]::Floor(($profileCandidates.Count - 1) * $cases[$key])]
    Write-Host "$key stocks=$($row.stocks) offset=$($row.offset)"
    foreach ($epoch in 1,2) {
        $stop = [int]$row.offset + 1
        Invoke-AstgnnSingle -Name "02-trace-$key-epoch$epoch" -FirstYear 2017 -LastYear 2017 -Epochs $epoch -Extra @('--perf-trace-offset',$row.offset,'--perf-trace-steps','1','--perf-trace-epoch',"$epoch",'--perf-max-epoch',"$epoch",'--perf-max-days',"$stop")
    }
}
```

若选中的股票数重复，从候选表中另选实际规模有区分的位置。热轮跑过完整第一轮及其验证后进入第二轮。详细 trace 用于比较 GRU、TGC、FactorPredictor、IFGSM、算子分配与同步。当前 use_resnet=False。吞吐量仍以无详细 trace 的运行衡量。

#### 行业先验配对

选用先验覆盖期内的 2018 预测年，两组都用相同的行情、日期偏移、种子和训练配置。首轮前 240 日用于吞吐对照，偏移 121 可选做独立 trace。覆盖期从 2007 年首个交易日起，适用于此预测年。

```powershell
$prior = (Resolve-Path -LiteralPath 'dataset\output\industry_prior_sw2021_monthly').Path
foreach ($gp in '0','0.01') {
    Invoke-AstgnnSingle -Name "02-industry-$gp" -FirstYear 2018 -LastYear 2018 -Epochs 1 -Extra @('--lambda-gp',$gp,'--industry-prior-dir',$prior,'--perf-max-days','240')
}
foreach ($gp in '0','0.01') {
    Invoke-AstgnnSingle -Name "02-industry-trace-$gp" -FirstYear 2018 -LastYear 2018 -Epochs 1 -Extra @('--lambda-gp',$gp,'--industry-prior-dir',$prior,'--perf-trace-offset','121','--perf-trace-epoch','1','--perf-trace-steps','1','--perf-max-days','122')
}
```

### 3. 线程数对照

```powershell
foreach ($threads in 1,2,4,8,14) {
    Invoke-AstgnnSingle -Name "03-threads-$threads" -FirstYear 2017 -LastYear 2017 -Epochs 1 -Extra @('--cpu-threads-per-worker',"$threads",'--perf-max-days','240')
}
```

每个配置都运行相同的 240 个真实训练交易日偏移。比较 epoch 文件的 updates/wall_ms、sample 文件和资源曲线。CSV 与拟合的开销单列。线程参数设置 PyTorch intra-op 线程数，LightGBM 沿用其独立的 1 线程配置。若差异接近波动，换顺序使用新目录复测。

如需热缓存对照，使用同样的线程配置，比较第二轮前 240 日。第一轮完整运行以构建年度缓存，比较时筛选 epoch=2。

```powershell
foreach ($threads in 1,2,4,8,14) {
    Invoke-AstgnnSingle -Name "03-warm-threads-$threads" -FirstYear 2017 -LastYear 2017 -Epochs 2 -Extra @('--cpu-threads-per-worker',"$threads",'--perf-max-epoch','2','--perf-max-days','240')
}
```

### 4. 近期截面压力

```powershell
Invoke-AstgnnSingle -Name '04-recent' -FirstYear 2025 -LastYear 2025 -Epochs 3
```

训练 2014–2023，验证 2024。若 4 GB 显存不足，保留失败的指标和最后成功的偏移，记录当时的卡上其他进程。显存不足本身是有效的容量结果。

### 5. 并行对照

```powershell
$sourceRoot = (Resolve-Path -LiteralPath 'dataset\data').Path
function Invoke-AstgnnEnsemble {
    param([string]$Name, [int]$Workers, [int]$Threads, [string[]]$Devices)
    python -B -u -m training.ensemble --source-root $sourceRoot --start-date 20060101 --end-date 20181231 --first-prediction-year 2017 --last-prediction-year 2017 --epochs 1 --device cuda:0 --seeds 0 47 --workers $Workers --cpu-threads-per-worker $Threads --cpu-interop-threads 1 --seed-devices @Devices --output-dir (Join-Path $benchmarkRoot $Name) --perf-dir (Join-Path $benchmarkRoot "$Name-perf")
    if ($LASTEXITCODE -ne 0) { throw "ASTGNN ensemble failed: $Name" }
}

Invoke-AstgnnEnsemble -Name '05-two-seeds-sequential-t2' -Workers 1 -Threads 2 -Devices @('cuda:0','cuda:0')
# 在确认有两张 GPU 的机器上，用同机串行为基准再测双卡并行
# Invoke-AstgnnEnsemble -Name '05-two-seeds-two-gpus-t2' -Workers 2 -Threads 2 -Devices @('cuda:0','cuda:1')
# 本机最后执行单卡竞争，保持与串行相同的 CPU 线程配置
Invoke-AstgnnEnsemble -Name '05-two-seeds-shared-gpu-t2' -Workers 2 -Threads 2 -Devices @('cuda:0','cuda:0')
```

串并行都用种子 0、47，且每个种子固定 intra-op=2、inter-op=1。从每个 seed 的 run_config.json 核对线程。两组均读取真实源行情并生成配对 CSV。记录以下三个同口径指标。

- 端到端加速比取父进程串行 run_wall ÷ 并行 run_wall，均包含数据准备和最终集成结果合并。
- 种子批次吞吐量取两种子有效更新数之和 ÷ 父进程 seed_execution_wall 秒数。两组都从面板加载开始，到两种子预测结果落盘为止。并行侧包含打包、spawn 和 mmap 的成本。另用 epoch_throughput.csv 比较各任务的训练循环吞吐。
- 单任务耗时取各 seed 的 seed_workflow_wall，均从面板可用、设备解析完成开始，到该种子预测文件落盘结束。按同种子配对比较。

本机 4 GB 单卡组若 OOM，保留报告和资源峰值，把该组合记为容量失败。失败组不计算加速比。

## 当前调用链和测点

| 环节 | 实际路径与测点 | 初步假设 |
|---|---|---|
| 数据入口 | training.train 直接读现有特征与掩码 CSV。training.ensemble 从源目录生成一次配对 CSV，随后 DayPanel 分别解析行情、校验掩码并构造张量 | Python CSV 逐行字典、排序、字符串和中间观测对象可能带来启动 CPU 与内存峰值 |
| 共享面板 | 单进程共用一个 DayPanel。并行父进程将行情、观测股票索引、股票池索引分别 cat 到三个连续存储后写入临时文件，Windows spawn 子进程逐个 mmap，经 split 得到视图 | 打包和磁盘 I/O 有一次性开销。mmap open 只覆盖映射建立，缺页开销还会出现在拟合和样本访问 |
| 年度准备 | 按训练、验证、预测三段定位交易日，训练期池内特征拟合预处理统计量，建年度节点映射，初始化模型和优化器，按需恢复 checkpoint | 每个预测年、每个种子重新拟合。近十年重叠产生重复的提取、拼接和拟合 |
| PreparedYear | 每年初始化空的 NormalizedDays 和 supervision。第一次访问该日才变换行情，缓存标签、有限值掩码和模型节点 ID。预测完成后释放年度对象 | epoch 1 包含冷缓存和首次 CUDA/Adam 分配，epoch 2、3 仍重建窗口。进程私有的年度缓存不会随原始面板 mmap 共享 |
| 历史样本 | 以当日池内股票建立全局位置表，分配 NaN 窗口，逐个历史交易日匹配股票、读取归一化特征并写入，最后将 NaN 填零。标签使用 T+1 至 T+11 两个交易日收盘价 | 若热轮仍由匹配或提取写入主导，再评估每日行号缓存与向量化。归一化缓存访问、写入和分配的分别计时有助于判断连续存储的上限 |
| 行业先验 | SavedIndustryPrior 定位月快照、缓存最近一次加载的位压缩矩阵、按当日股票切片解码。TGC 启用时再拷贝目标与掩码并做图正则 | 跨月会重读，按日切片与传输重复。默认 lambda_gp=0，默认样本只有学习图 |
| 模型与图 | 当前执行 GRU → TGC → FactorPredictor，两个训练入口的 use_resnet=False。TGC 计算稠密 M @ M.T、ReLU、softmax、邻接聚合，预测头生成因子 Z 与分数 C | 截面股票数增长时关注平方级图存储与图算子。按 stocks 分桶比较 2017 和 2025 |
| 对抗与更新 | 每个可用交易日有一次干净前向、三个 IFGSM 前向及输入梯度、一次最终对抗前向。合成预测、正交、可选图损失后整体反传和 AdamW 更新 | 同一截面多次经过 GRU、TGC、预测头。isfinite 的标量分支和 loss.item() 是现有 GPU 等待点，Profiler 对照 cudaMemcpy 与同步调用 |
| 验证和树 | 每轮验证并在改善时保存 CPU 上的最佳权重。恢复最佳权重后，重新提取近期训练年及验证年因子。CPU LightGBM 拟合并按验证 MSE 选 boosting 轮次，再逐日从预测年因子生成分数 | 因子提取的 GPU→CPU 复制和重新组窗、单线程树预测可能主导模型训练之后的阶段 |
| 结果和 checkpoint | checkpoint 每 100 个训练交易日保存，且每轮保存。临时文件替换承载模型、优化器、预处理及验证最优状态。单种子输出 CSV 或 Parquet，集成写每种子 Parquet 再校验键和平均 | GPU 状态写盘和多种子同时落盘可能使 P95 抬高。LightGBM booster 随年度预测使用，现有流程不单独保存 booster |

## 开关、结果和判读

- 两个入口均接受 --perf-dir、--perf-sample-every（默认每 20 个交易日偏移）、--perf-trace-offset 和 --perf-trace-steps（默认 3），--perf-trace-epoch 指定采样轮次（默认 1）。未提供 perf-dir 时，详细计时、资源监控和 trace 关闭。train 的 --perf-max-days 在 --perf-max-epoch 指定轮次到达给定日数后停止，默认停止轮次为 1，短跑边界会在日志记录循环秒数。已有 checkpoint 的续跑使用普通完整测试命令并加 --resume，短跑和 trace 要求新运行。
- 每次开启 perf 生成带时间戳和随机尾缀的会话目录。单种子文件在 single 目录，集成父进程文件在 ensemble，各种子的文件分别在 seed-0、seed-47 等目录。模型 checkpoint、日志和预测输出放在相应测试目录。
- run_config.json 记录运行参数、模型有效配置、PID、线程数、软件和可检测的硬件。progress.json 记录最近一次采样的预测年、epoch、偏移及当前运行累计更新数。日志在 CSV 读取、年度阶段及 checkpoint 节点继续输出，重定向或无 TTY 时进度条可能不刷新。
- stage_timing.csv 记录全链路调用，epoch_timing.csv 记录训练日循环含轮内 checkpoint。epoch 后的验证、选模和轮末 checkpoint 在 stage 文件中。checkpoint_save_in_loop 与 checkpoint_save_epoch_end 分开记录。epoch_throughput.csv 同时给出含轮内 checkpoint 的实测吞吐及扣除轮内保存墙钟的吞吐，轮末保存属于独立阶段。module_timing.csv 记录采样模块，sample_timing.csv 记录采样样本子步骤。因子提取有训练与验证各一条调用。逐日 LightGBM 时间包含其 Python 与张量包装边界。
- resource_usage.csv 记录宿主 CPU、系统内存、进程 CPU 与内存、全机磁盘吞吐及卡级 GPU 使用率、显存和可用功耗。进程 CPU 可以超过 100%，例如两个核心全忙时约 200%。Windows 的 private 字段是私有提交量，RSS 包含驻留的共享映射。看系统内存变化、各进程私有值及独立 RSS 峰值，避免相加 mmap 页。GPU 卡级显存含其他进程。cuda_memory.csv 给出 PyTorch 分配器的进程峰值。resource_peaks.json 汇总资源采样峰值。
- profiler_trace.json 可在支持 Chrome Trace 的查看器中打开，按 GPU stream、memcpy 和同步调用比对。profiler_operators.txt 包含聚合算子 CPU/GPU 时间、调用次数和内存列，以运行时支持的列为准。CUDA Event 记录当前流区间，有可能包含排队间隙。主机 wall 时间包含已有阻塞，和 CUDA 时间不能相加。clean_forward、IFGSM、TGC、样本缓存访问等父段均含子段。仅用 profiler 自身耗时定位算子，用调用栈归因。短期采样的模块 calls、平均和分位数只代表采样集合。
- 先读 performance_summary.md 和 epoch_timing.csv，确认首轮、热轮、每秒有效更新与运行状态。再用 stage_timing.csv 找端到端大项。接着按 year、epoch、offset、stocks 联结 module_timing.csv 和 sample_timing.csv，并对照资源曲线。区分恢复段与完整 epoch。系统采样有间隔，GPU 瞬时峰值可能只在分配器中可见。
- 性能采样会增加 Python 计时调用、事件记录、周期性资源查询等开销。详细 trace 启用 shape、stack 与内存记录，额外开销更高。当前训练入口的模型、参数更新、缓存和数据口径沿用原实现。
- 需要中断时按一次 Ctrl+C，等待 traceback 或清理结束。并行任务的执行器可能等待已启动的子进程退出。优先在日志出现 checkpoint saved 后中断。恢复使用原目录、原数据和原参数加 --resume。单种子如果已经生成最终预测，入口会拒绝覆盖。短跑可能留下 .tmp 预测文件或心跳 checkpoint，属于该临时测试目录。强制终止会丢失尚未汇总的计时，最后一个原子替换成功的 checkpoint 仍可用于相同配置的完整训练。

## 第二轮：训练日墙钟对账（2018 热缓存）

12 月 9 日基准中，2018 第 3 轮训练循环为 331.728 秒、2,421 次有效更新，即 137.0 ms/更新。模块文件中的 122 条有效步骤是采样数。互斥顶层区域在这 122 步的主机墙钟合计 17.253 秒，平均 141.4 ms。样本平均已经与完整轮次的每更新墙钟处于同一量级。抽样和整轮分母不同，原数据无法计算精确未分类占比。

### 训练日调用链

```mermaid
flowchart TD
    A["tqdm 取下一交易日"] --> B["股票池 / PreparedYear.labels"]
    B --> C{"股票数及有效标签"}
    C -- 跳过 --> K["指标格式化 / tqdm.set_postfix"]
    C -- 有效 --> D["组装历史窗口 / 补零"]
    D --> E["窗口 H2D / zero_grad / 可选先验 / 标签 H2D"]
    E --> F["干净前向：GRU → TGC → FactorPredictor"]
    F --> G["预测损失 / 正交损失 / 可选图正则"]
    G --> H["IFGSM：重复前向与输入梯度，然后计算最终对抗前向及损失"]
    H --> I["有限值标量分支 → 主反向 → AdamW"]
    I --> J["loss.detach().item() / 更新计数"]
    J --> K
    K --> L["轮内 checkpoint：序列化 / 替换 / 日志"]
    L --> M["采样时写 progress.json、查询分配器"]
    M --> A
```

第 3 轮由同进程完成前两轮以保留 PreparedYear 热缓存。以下第一条只在第三轮前 240 个交易日记录短跑边界。第二条可选，覆盖完整第三轮用于与旧基准逐轮对账。两条都在 Code 目录、astgnn 环境运行，复用本手册开头的 PowerShell 函数。模型、数据、种子与参数沿用基准。

```powershell
Invoke-AstgnnSingle -Name '06-hot-day-breakdown' -FirstYear 2018 -LastYear 2018 -Epochs 3 -Extra @('--perf-day-breakdown','--perf-max-epoch','3','--perf-max-days','240')
# 需要完整第 3 轮分布时再执行
# Invoke-AstgnnSingle -Name '06-full-day-breakdown' -FirstYear 2018 -LastYear 2018 -Epochs 3 -Extra @('--perf-day-breakdown')
```

详细 Profiler 单独运行。下面从已确认的 12 月 9 日基准中选 2018 第 3 轮 IFGSM 主机耗时接近中位值、且偏移小于 240 的有效截面，避开心跳保存。追踪一个交易日后停止。可把中位下标改为 90% 分位对照高延迟步骤，使用不同 Name。

```powershell
$previousModules = 'E:\dzrh\astgnn-perf-20261209-094958\01-baseline\perf\20261209-101440-a643a4d9\single\module_timing.csv'
$hotCandidates = @(Import-Csv -LiteralPath $previousModules |
    Where-Object { $_.year -eq '2018' -and $_.epoch -eq '3' -and $_.name -eq 'IFGSM' -and
        [int]$_.offset -lt 240 -and (([int]$_.offset + 1) % 100 -ne 0) } |
    Sort-Object { [double]$_.wall_ms })
if (-not $hotCandidates.Count) { throw '找不到可追踪的有效步骤。' }
$hotOffset = [int]$hotCandidates[[int][Math]::Floor(($hotCandidates.Count - 1) / 2)].offset
Invoke-AstgnnSingle -Name "06-hot-trace-$hotOffset" -FirstYear 2018 -LastYear 2018 -Epochs 3 -Extra @('--perf-trace-epoch','3','--perf-trace-offset',"$hotOffset",'--perf-trace-steps','1','--perf-max-epoch','3','--perf-max-days',"$($hotOffset + 1)")
```

### 看结果

- 每次运行的 perf 会话下进入 single。training_day_timing.csv 每日一行，含日期、股票数、是否完成更新、互斥顶层主机毫秒、日间迭代间隙及监控尾段。日间间隙包含 tqdm 刷新、Python 迭代和探针记账。指标统计和 checkpoint 各有独立列。第一日之前及最后一日之后的开销归到整轮边界。
- training_day_distribution.csv 按有效更新和跳过分别给出均值、P50、P95 和最大值。epoch_reconciliation.csv 将所有训练日对账到整轮墙钟。unexplained_pct 定义为（日内顶层区间之外的时间 + 轮边界）÷ 整轮时间，已列出的日间间隙和监控尾段单列。其他日内耗时含 Python 分派、张量引用释放、分支与计时器记账。若这一列仍大，结合 trace 判断是否需要更细测点。
- module_timing.csv 的 GRU、TGC 和预测头嵌套在干净前向或对抗分支，不能与父段相加。CUDA Event 流区间独立报告，覆盖采样步骤，无额外逐操作同步。主机的 finite_check 涵盖现有 CUDA 标量判断，loss_item 涵盖现有标量回传及其等待。窗口和标签 H2D 分列。GPU 上排队的梯度和更新也可能在后续标量读取时结算。
- profiler_operators.txt 查看算子时间和内存，profiler_trace.json 核对 aten::item、aten::_local_scalar_dense、aten::to、aten::copy_、cudaMemcpy 及 CUDA 同步调用，并对应 CUDA stream 的空档。CPU 张量分配可查看 empty/full 等操作。训练日主要路径没有显式 .cpu() 或 .numpy()，年度因子提取和 LightGBM 转换发生在训练循环外。轮内 checkpoint 的 GPU 张量序列化另有测点。
- 将 training_day_timing.csv 的 start_counter_s 按 run_config.json 中的 timing_clock_counter_s 和 timing_clock_utc 换算成 UTC，以便与 resource_usage.csv 对照。资源采样约两秒一次，用于观察功耗和空闲趋势，毫秒级 GPU 等待以 trace 为准。详细 trace 会改变采样步骤墙钟，吞吐与未分类占比用独立的无 trace 运行判读。
