"""Download BasicDaily raw CSVs with interface-specific request batches."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import heapq
from http.client import IncompleteRead
from itertools import count, zip_longest
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import tempfile
import time

import pandas as pd


STOCK_INFO = Path(__file__).resolve().parent / "zxy" / "ZXY_STK_INFO_AH"
ASHARE_CODE = r"[0-9]{6}\.(XSHG|XSHE)"
PRICE = {
    "open": "openPrice",
    "high": "highestPrice",
    "low": "lowestPrice",
    "close": "closePrice",
    "preClose": "preClosePrice",
    "vwap": "vwap",
    "volume": "turnoverVol",
}


def day(value):
    value = str(value).replace("-", "")
    return int(datetime.strptime(value, "%Y%m%d").strftime("%Y%m%d"))


def master_stocks(directory, table):
    # 使用交易代码命名，接口请求使用主表中的证券 ID。
    master = pd.read_parquet(directory / f"{table}.parquet", columns=["code", "secID"])
    rows = master.loc[master["code"].str.fullmatch(ASHARE_CODE, na=False)].drop_duplicates()
    if rows.empty or rows["secID"].isna().any() or rows["secID"].eq("").any():
        raise ValueError("Stock master has no usable A-share code/secID mapping")
    if rows["code"].duplicated().any() or rows["secID"].duplicated().any():
        raise ValueError("Stock master has an ambiguous code/secID mapping")
    return dict(rows.sort_values("code").itertuples(index=False, name=None))


FINANCIAL = ("fdmt_is", "fdmt_bs")
FINANCIAL_FIELDS = [
    "secID", "publishDate", "actPubtime", "endDate", "endDateRep",
    "mergedFlag", "reportType", "fiscalPeriod", "currencyCD", "updateTime",
]

BASIC_DAILY_FIELDS = {
    "fdmt_is": [*FINANCIAL_FIELDS, "NIncomeAttrP"],
    "fdmt_bs": [*FINANCIAL_FIELDS, "TEquityAttrP"],
    "unadjusted": [
        "secID", "tradeDate", *PRICE.values(), "actPreClosePrice",
        "turnoverValue", "dealAmount", "isOpen", "PE", "PE1", "PB",
    ],
    "adjusted": ["secID", "tradeDate", *PRICE.values(), "accumAdjFactor"],
    "limits": ["secID", "tradeDate", "limitUpPrice", "limitDownPrice"],
    "st": ["secID", "tradeDate", "STflg"],
    "halt": ["secID", "haltBeginTime", "haltEndTime"],
    "ipo": ["secID", "eventProcessCD", "listDate", "issuePrice"],
    "equ_share": ["secID", "changeDate", "publishDate", "totalShares", "nonrestfloatA"],
}


def raw_queries(financial_only=False):
    from client import DataAPI

    queries = {
        "unadjusted": (DataAPI.MktEqudGet, {"tradeDate": "", "isOpen": ""}),
        "adjusted": (DataAPI.MktEqudAdjAfGet, {"tradeDate": "", "isOpen": ""}),
        "limits": (DataAPI.MktLimitGet, {"tradeDate": "", "exchangeCD": "",
                                        "assetClass": ""}),
        "st": (DataAPI.SecSTGet, {}),
        "halt": (DataAPI.SecHaltGet, {}),
        # 修改点：下载已上市的 IPO 记录，保留上市日和发行价供离线构建。
        "ipo": (DataAPI.EquIPOGet, {
            "beginDate": "", "endDate": "", "eventProcessCD": "9",
        }),
        # 股本查询不限制起始日，保留构建首日之前已生效的股本记录。
        "equ_share": (DataAPI.EquShareGet, {
            "beginDate": "", "partyID": "", "publishDateBegin": "", "publishDateEnd": "",
        }),
    }

    if financial_only:
        queries = {
            "fdmt_is": (DataAPI.FdmtISGet, {"reportType": ["Q1", "S1", "CQ3", "A"]}),
            "fdmt_bs": (DataAPI.FdmtBSGet, {"reportType": ["Q1", "S1", "Q3", "A"]}),
        }
    for name, (_, options) in queries.items():
        options["field"] = BASIC_DAILY_FIELDS[name]
    return queries


def request_raw(name, api, options, sec_id, begin, end):
    params = {"beginDate": str(begin), "endDate": str(end), "field": "", **options}
    if name in FINANCIAL:
        params.update(publishDateBegin=str(begin), publishDateEnd=str(end))
    frame = api(secID=sec_id, ticker="", pandas="1", **params)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name}: expected a DataFrame")
    fields = options.get("field")
    if fields:
        missing = set(fields) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing requested fields: {sorted(missing)}")
        return frame[fields]
    return frame

DAILY = {"unadjusted", "adjusted", "limits", "st"}

# 修改点：接口分别配置股票批大小。这些是起跑参数，不代表网关容量。
DEFAULT_BATCH_SIZES = {
    "unadjusted": 10, "adjusted": 10, "limits": 20, "st": 40,
    "halt": 60, "ipo": 60, "equ_share": 60,
}


@dataclass(frozen=True)
class Task:
    name: str
    offset: int
    codes: tuple[str, ...]
    begin: int
    end: int

    @property
    def key(self):
        return f"{self.name}-{self.offset}-{self.begin}-{self.end}"


def listing_intervals(path, securities, begin, end):
    master = pd.read_parquet(path, columns=["code", "secID", "listDate", "delistDate"])
    identities = set(securities.items())
    intervals = {}
    for code, sec_id, listed, delisted in master.itertuples(index=False, name=None):
        if (code, sec_id) not in identities:
            continue
        first = begin if pd.isna(listed) else max(begin, day(str(listed)[:10]))
        last = end if pd.isna(delisted) else min(end, day(str(delisted)[:10]))
        pair = (first, last)
        if code in intervals and intervals[code] != pair:
            raise ValueError(f"Conflicting listing dates for {code}/{sec_id}")
        intervals[code] = pair
    missing = securities.keys() - intervals.keys()
    if missing:
        raise ValueError(f"Listing master has no matching security: {sorted(missing)[0]}")
    return intervals


def date_windows(begin, end, days):
    if days is None:
        yield begin, end
        return
    first = datetime.strptime(str(begin), "%Y%m%d").date()
    last = datetime.strptime(str(end), "%Y%m%d").date()
    while first <= last:
        finish = first + timedelta(days=min(days - 1, (last - first).days))
        yield day(first), day(finish)
        first = finish + timedelta(days=1)


def reuse_index(args, queries):
    # 修改点：只检查已有逐股 CSV，复用单位是股票和接口。
    source = getattr(args, "reuse_raw", None)
    if source is None:
        return {}
    if not source.is_dir():
        raise FileNotFoundError(source)

    reused = {}
    for code, sec_id in args.securities.items():
        for name, (_, options) in queries.items():
            path = source / code / f"{name}.csv"
            if not path.is_file() or path.stat().st_size == 0:
                continue
            try:
                frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            except (pd.errors.ParserError, ValueError):
                continue
            if not set(options["field"]) <= set(frame.columns) or not frame["secID"].eq(sec_id).all():
                continue
            if name in DAILY:
                if frame.empty and name != "st":
                    continue
                dates = frame["tradeDate"].str.replace("-", "", regex=False)
                if not (dates.str.fullmatch(r"[0-9]{8}") &
                        dates.between(str(args.begin), str(args.end))).all():
                    continue
                if name != "st" and frame.assign(tradeDate=dates).duplicated(["secID", "tradeDate"]).any():
                    continue
            reused[code, name] = path.resolve()
    return reused


def reuse_snapshot(reused):
    inventory = []
    for (code, name), path in sorted(reused.items()):
        stat = path.stat()
        inventory.append([code, name, str(path), stat.st_size, stat.st_mtime_ns])
    return inventory



def plan_tasks(securities, intervals, begin, end, sizes, windows, reused):
    # 修改点：每个接口生成独立任务。逐日接口裁剪上市区间，事件接口保留原口径。
    tasks = {}
    for name, size in sizes.items():
        codes = tuple(code for code in securities if (code, name) not in reused)
        source = []
        for offset in range(0, len(codes), size):
            batch = codes[offset:offset + size]
            if name in DAILY:
                active = tuple(code for code in batch if intervals[code][0] <= intervals[code][1])
                if not active:
                    continue
                first = min(intervals[code][0] for code in active)
                last = max(intervals[code][1] for code in active)
                for left, right in date_windows(first, last, windows.get(name)):
                    members = tuple(code for code in active
                                    if intervals[code][0] <= right and intervals[code][1] >= left)
                    if members:
                        source.append(Task(name, offset, members, left, right))
            else:
                source.append(Task(name, offset, batch, begin, end))
        tasks[name] = source
    # 修改点：轮流放入各接口任务，避免一个接口独占全局待发队列。
    return [task for group in zip_longest(*tasks.values()) for task in group if task is not None]


def checkpoint_path(args):
    suffix = ".financial.checkpoint" if getattr(args, "financial_only", False) else ".checkpoint"
    return args.raw.with_name(args.raw.name + suffix)


def prepare_checkpoint(args, tasks, queries, batch_sizes, window_days, reused):
    checkpoint = checkpoint_path(args)
    checkpoint.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint / "manifest.json"
    config = {
        "version": "1204-1",
        "securities": list(args.securities.items()),
        "begin": args.begin, "end": args.end,
        "batch_sizes": batch_sizes, "window_days": window_days,
        "options": {name: options for name, (_, options) in queries.items()},
        "tasks": [asdict(task) for task in tasks],
    }
    if reused:
        config["reused_csvs"] = reuse_snapshot(reused)
    expected = json.dumps(config, ensure_ascii=False, indent=2)
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != expected:
            raise ValueError(f"{checkpoint}: configuration changed; use the original configuration or a new --raw")
    else:
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(expected, encoding="utf-8")
        temporary.replace(manifest)
    return checkpoint


def download(task, securities, queries):
    api, options = queries[task.name]
    ids = [securities[code] for code in task.codes]
    started = time.monotonic()
    frame = request_raw(task.name, api, options, ids, task.begin, task.end)
    if not frame["secID"].isin(ids).all():
        raise ValueError(f"{task.key}: response contains unexpected secID")
    if task.name in DAILY and not frame.empty:
        dates = frame["tradeDate"].astype(str).str.replace("-", "", regex=False)
        if not (dates.str.fullmatch(r"[0-9]{8}") & dates.between(str(task.begin), str(task.end))).all():
            raise ValueError(f"{task.key}: invalid or out-of-range tradeDate")
        if task.name != "st" and frame.assign(tradeDate=dates).duplicated(["secID", "tradeDate"]).any():
            raise ValueError(f"{task.key}: duplicate security/date rows")
    return frame, time.monotonic() - started


def save_task(checkpoint, task, securities, frame):
    # 修改点：独立写盘线程拆分逐股 CSV，原子提交整个请求任务。
    started = time.monotonic()
    groups = {sec_id: rows for sec_id, rows in frame.groupby("secID", sort=False)}
    with tempfile.TemporaryDirectory(prefix=".writing-", dir=checkpoint) as temp:
        staged = Path(temp) / "task"
        staged.mkdir()
        for code in task.codes:
            rows = groups.get(securities[code], frame.iloc[:0])
            rows.to_csv(staged / f"{code}.csv", index=False, encoding="utf-8-sig")
        destination = checkpoint / task.key
        # 修改点：Windows 短暂占用目录时，只重试本地提交，保留已写好的 CSV。
        for attempt in range(6):
            try:
                staged.rename(destination)
                break
            except PermissionError as error:
                if (getattr(error, "winerror", None) not in (5, 32, 33)
                        or destination.exists() or attempt == 5):
                    raise
                delay = 0.25 * 2 ** attempt
                print(f"{task.key} | local commit retry {attempt + 1}/5 in {delay:g}s", flush=True)
                time.sleep(delay)
    return time.monotonic() - started


def schedule(args, checkpoint, tasks, queries, reused):
    from client import GatewayError

    # 修改点：接口之间设完成关卡，涨跌停、未复权、后复权最后执行。
    interface_order = ("st", "halt", "ipo", "equ_share", "limits", "unadjusted", "adjusted")
    by_interface = {name: deque() for name in (*interface_order, *FINANCIAL) if name in queries}
    for task in tasks:
        committed = checkpoint / task.key
        if committed.is_dir():
            for code in task.codes:
                part = committed / f"{code}.csv"
                if not part.is_file() or part.stat().st_size == 0:
                    raise ValueError(f"Committed task has missing or empty CSV: {part}")
        else:
            by_interface[task.name].append((task, 0))
    completed = len(tasks) - sum(len(queue) for queue in by_interface.values())
    print(f"Saved request tasks: {completed}/{len(tasks)}", flush=True)
    phases = deque(by_interface.items())
    ready = deque()
    active_interface = None
    delayed = []
    ticket = count()
    requests = {}
    writes = {}
    cooldown = 0.0
    metrics = {name: [0, 0, 0.0, 0.0, 0] for name in queries}

    # 修改点：一个全局请求线程池和一个写盘线程，积压有界。
    with ThreadPoolExecutor(max_workers=args.workers) as pool, ThreadPoolExecutor(max_workers=1) as writer:
        while phases or active_interface is not None:
            if not (ready or requests or writes or delayed):
                if active_interface is not None:
                    publish_interface(args, checkpoint, active_interface, tasks,
                                      queries[active_interface][1], reused)
                    active_interface = None
                if not phases:
                    break
                active_interface, ready = phases.popleft()
                print(f"Starting interface {active_interface}: {len(ready)} pending tasks", flush=True)
                if not ready:
                    continue
            now = time.monotonic()
            while delayed and delayed[0][0] <= now:
                ready.append(heapq.heappop(delayed)[2])
            while ready and len(requests) < args.workers and len(requests) + len(writes) < 2 * args.workers and now >= cooldown:
                task, attempt = ready.popleft()
                future = pool.submit(download, task, args.securities, queries)
                requests[future] = (task, attempt, time.monotonic())
                print(f"{task.key} | submitted | {len(task.codes)} stocks", flush=True)
            wakeups = [delayed[0][0]] if delayed else []
            if ready and now < cooldown:
                wakeups.append(cooldown)
            timeout = min(30, max(0, min(wakeups) - now)) if wakeups else 30
            if not requests and not writes:
                if ready or delayed:
                    time.sleep(timeout)
                continue
            done, _ = wait(requests.keys() | writes.keys(), timeout=timeout, return_when=FIRST_COMPLETED)
            if not done and timeout == 30:
                active = ", ".join(f"{t.key} {time.monotonic() - sent:.0f}s"
                                   for t, _, sent in requests.values())
                print(f"Waiting: {len(requests)} requests, {len(writes)} writes, "
                      f"{len(ready)} queued, {len(delayed)} retries | {active}", flush=True)
            for future in done:
                if future in writes:
                    task, rows, seconds = writes.pop(future)
                    disk = future.result()
                    completed += 1
                    totals = metrics[task.name]
                    totals[0] += 1
                    totals[1] += rows
                    totals[2] += seconds
                    totals[3] += disk
                    print(f"Saved {completed}/{len(tasks)} | {task.key} | {rows:,} rows | "
                          f"request {seconds:.1f}s, {rows / max(seconds, 0.001):,.0f} rows/s | "
                          f"write {disk:.1f}s | {totals[4]} failures for {task.name}", flush=True)
                    continue
                task, attempt, _ = requests.pop(future)
                try:
                    frame, seconds = future.result()
                except (GatewayError, IncompleteRead) as error:
                    # 修改点：退避进入延迟队列，不占请求工作线程。
                    metrics[task.name][4] += 1
                    message = str(error)
                    status = re.match(r"网关返回 (429|500|502|503|504):", message)
                    transient = isinstance(error, IncompleteRead) or message.startswith(
                        ("无法连接网关", "请求网关超时", "与网关通信失败")
                    )
                    if not (status or transient) or attempt >= args.retries:
                        raise RuntimeError(f"{task.key}: request failed") from error
                    due = time.monotonic() + min(60, 5 * 2 ** min(attempt, 4))
                    if status and status[1] == "429":
                        cooldown = max(cooldown, due)
                    heapq.heappush(delayed, (due, next(ticket), (task, attempt + 1)))
                    print(f"{task.key} | retry {attempt + 1}/{args.retries} | {message}", flush=True)
                    continue
                written = writer.submit(save_task, checkpoint, task, args.securities, frame)
                writes[written] = (task, len(frame), seconds)
                del frame
    for name, (count_saved, rows, seconds, disk, failures) in metrics.items():
        print(f"{name}: {count_saved} new tasks, {rows:,} rows, "
              f"{seconds:.1f}s request, {disk:.1f}s write, {failures} failures", flush=True)


def publish_interface(args, checkpoint, name, tasks, options, reused):
    # 修改点：单个接口完成后，将该接口的 CSV 发布到正式逐股目录。
    markers = checkpoint / ".published-interfaces"
    markers.mkdir(exist_ok=True)
    marker = markers / name
    destinations = {code: args.raw / code / f"{name}.csv" for code in args.securities}
    if marker.is_dir() and all(path.is_file() and path.stat().st_size > 0
                               for path in destinations.values()):
        print(f"Interface {name} already published", flush=True)
        return
    if marker.is_dir():
        marker.rmdir()

    parts = {}
    for task in sorted((task for task in tasks if task.name == name),
                       key=lambda task: (task.begin, task.end)):
        for code in task.codes:
            parts.setdefault(code, []).append(checkpoint / task.key / f"{code}.csv")
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=args.raw.parent) as temp:
        staged = Path(temp)
        for code in args.securities:
            target = staged / f"{code}.csv"
            sources = parts.get(code, [])
            if (code, name) in reused:
                # 复用文件复制到成品，避免与只读来源共享文件内容。
                copyfile(reused[code, name], target)
            elif len(sources) == 1:
                # 修改点：目标文件系统不支持硬链接时，复制已经保存的 CSV。
                try:
                    os.link(sources[0], target)
                except OSError as error:
                    if getattr(error, "winerror", None) not in (1, 17, 50):
                        raise
                    copyfile(sources[0], target)
            else:
                frame = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False)
                                   for path in sources], ignore_index=True) if sources else (
                    pd.DataFrame(columns=options["field"])
                )
                frame.to_csv(target, index=False, encoding="utf-8-sig")
        output = args.raw.resolve()
        for code, destination in destinations.items():
            if destination.parent.resolve().parent != output:
                raise ValueError(f"Stock output directory resolves outside the output root: {destination.parent}")
            destination.parent.mkdir(exist_ok=True)
            (staged / f"{code}.csv").replace(destination)
    marker.mkdir()
    print(f"Published interface {name}: {len(destinations)} stock CSVs to {args.raw}", flush=True)


def fetch_batch(args):
    source = getattr(args, "reuse_raw", None)
    if source is not None:
        source = source.resolve()
        output = args.raw.resolve()
        checkpoint = args.raw.with_name(args.raw.name + ".checkpoint").resolve()
        # 修改点：只读来源与输出及检查点目录必须分开。
        for destination in (output, checkpoint):
            if (destination == source or source in destination.parents
                    or destination in source.parents):
                raise ValueError("Output and checkpoint must be separate from the read-only CSV source")
    financial_only = getattr(args, "financial_only", False)
    output_marker = checkpoint_path(args) / ".progressive-output"
    if args.raw.exists() and (not args.raw.is_dir() or
                              (not financial_only and not output_marker.is_file())):
        raise FileExistsError(args.raw)
    if args.begin > args.end or args.workers < 1 or args.retries < 0 or not args.securities:
        raise ValueError("Expected valid dates, positive workers and nonempty securities")
    queries = raw_queries(financial_only)
    defaults = dict.fromkeys(FINANCIAL, 5) if financial_only else DEFAULT_BATCH_SIZES
    sizes = {**defaults, **getattr(args, "batch_sizes", {})}
    windows = getattr(args, "window_days", {})
    if sizes.keys() != queries.keys() or any(size < 1 for size in sizes.values()):
        raise ValueError("Expected positive batch sizes for known interfaces")
    if not windows.keys() <= DAILY or any(days < 1 for days in windows.values()):
        raise ValueError("Date windows require positive days and a daily interface")
    listing = getattr(args, "listing_master", STOCK_INFO / "AShareLSDE.parquet")
    intervals = listing_intervals(listing, args.securities, args.begin, args.end)
    reused = reuse_index(args, queries)
    for name in queries:
        count_reused = sum(source == name for _, source in reused)
        print(f"{name}: reusing {count_reused}/{len(args.securities)} stock CSVs", flush=True)
    tasks = plan_tasks(args.securities, intervals, args.begin, args.end, sizes, windows, reused)
    checkpoint = prepare_checkpoint(args, tasks, queries, sizes, windows, reused)
    print("No verified gateway row limit; compare coverage before trusting large responses.", flush=True)
    # 修改点：允许同一任务重启后向已有的正式目录补齐其他接口。
    output_marker.touch(exist_ok=True)
    args.raw.mkdir(exist_ok=True)
    schedule(args, checkpoint, tasks, queries, reused)
    print(f"Raw CSVs: {args.raw}", flush=True)


def positive_overrides(items, parser):
    result = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not value.isdecimal() or int(value) < 1 or name in result:
            parser.error(f"Expected a unique interface=positive_integer, got {item!r}")
        result[name] = int(value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", nargs="+")
    parser.add_argument("--financial-only", action="store_true",
                        help="Append income and balance statement CSVs to the per-stock directories")
    parser.add_argument("--stock-master", choices=("AShareL", "AShareLSDE"), default="AShareLSDE")
    parser.add_argument("--stock-info-dir", type=Path, default=STOCK_INFO)
    parser.add_argument("--begin", type=day, required=True)
    parser.add_argument("--end", type=day, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--batch-size", action="append", default=[], metavar="INTERFACE=N")
    parser.add_argument("--window-days", action="append", default=[], metavar="INTERFACE=N")
    parser.add_argument("--reuse-raw", type=Path, help="Existing per-stock CSV directory")
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    args.batch_sizes = positive_overrides(args.batch_size, parser)
    args.window_days = positive_overrides(args.window_days, parser)
    args.listing_master = args.stock_info_dir / f"{args.stock_master}.parquet"
    securities = master_stocks(args.stock_info_dir, args.stock_master)
    if args.stocks:
        if len(set(args.stocks)) != len(args.stocks) or any(code not in securities for code in args.stocks):
            parser.error("--stocks must contain unique, known trading codes")
        securities = {code: securities[code] for code in args.stocks}
    args.securities = securities
    fetch_batch(args)


if __name__ == "__main__":
    main()

