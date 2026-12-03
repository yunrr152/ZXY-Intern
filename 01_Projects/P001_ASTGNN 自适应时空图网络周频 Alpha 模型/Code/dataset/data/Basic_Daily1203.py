"""Download complete BasicDaily CSVs by stock batch, without date splits."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
import heapq
from http.client import IncompleteRead
from itertools import count
import json
import os
from pathlib import Path
import re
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
DAILY = {"unadjusted", "adjusted", "limits", "st"}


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


BASIC_DAILY_FIELDS = {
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


def raw_queries():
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

    for name, (_, options) in queries.items():
        options["field"] = BASIC_DAILY_FIELDS[name]
    return queries


def request_raw(name, api, options, sec_id, begin, end):
    params = {"beginDate": str(begin), "endDate": str(end), "field": "", **options}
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


def prepare_checkpoint(args, ranges, queries):
    checkpoint = args.raw.with_name(args.raw.name + ".checkpoint")
    checkpoint.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint / "manifest.json"
    config = {
        "version": 1,
        "securities": list(args.securities.items()),
        "batch_size": args.batch_size,
        "ranges": ranges,
        "options": {name: options for name, (_, options) in queries.items()},
    }
    expected = json.dumps(config, ensure_ascii=False, indent=2)
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != expected:
            raise ValueError(f"{checkpoint}: checkpoint parameters differ; use the original arguments or a new --raw")
    else:
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(expected, encoding="utf-8")
        temporary.replace(manifest)
    return checkpoint


def fetch_batch(args):
    from client import GatewayError

    if args.raw.exists():
        raise FileExistsError(args.raw)
    queries = raw_queries()
    stock_info = getattr(args, "listing_master", STOCK_INFO / "AShareLSDE.parquet")

    # 修改点：只缩短逐日接口的查询区间，保留股本、IPO 和跨期停牌的查询口径。
    master = pd.read_parquet(
        stock_info, columns=["code", "secID", "listDate", "delistDate"]
    )
    selected = set(args.securities.items())
    coverage = {}
    for code, sec_id, listed, delisted in master.itertuples(index=False, name=None):
        if (code, sec_id) not in selected:
            continue
        start = args.begin if pd.isna(listed) else int(str(listed)[:10].replace("-", ""))
        end = args.end
        if not pd.isna(delisted):
            end = min(end, int(str(delisted)[:10].replace("-", "")))
        interval = [max(args.begin, start), end]
        if code in coverage and coverage[code] != interval:
            raise ValueError(f"Conflicting listing dates for {code}/{sec_id}")
        coverage[code] = interval

    # 修改点：按股票批保存进度，配置变更时由 manifest 校验。
    config = {
        "adaptive_version": 1,
        "begin": args.begin,
        "end": args.end,
        "row_limit": None,
        "coverage": coverage,
    }
    checkpoint = prepare_checkpoint(args, config, queries)
    codes = list(args.securities)
    starts = list(range(0, len(codes), args.batch_size))
    unfinished = [start for start in starts if not (checkpoint / f"batch-{start}").is_dir()]

    # 修改点：不同批次和接口共享线程池。
    print("No confirmed row limit configured; silent truncation cannot be detected.", flush=True)
    started = time.monotonic()
    submitted = throttled = 0
    completed_batches = len(starts) - len(unfinished)
    print(f"Stock batches already saved: {completed_batches}/{len(starts)}", flush=True)
    unfinished = deque(unfinished)
    remaining = {}
    ready = deque()
    pending = {}
    delayed = []
    sequence = count()
    cooldown = 0.0

    # 修改点：单个接口返回后立即写逐股 CSV，全部写成后才提交接口标记。
    def save_interface(start, name, frame):
        partial = checkpoint / f"partial-{start}"
        markers = partial / ".interfaces"
        markers.mkdir(parents=True, exist_ok=True)
        groups = {sec_id: rows for sec_id, rows in frame.groupby("secID", sort=False)}
        for code in codes[start:start + args.batch_size]:
            folder = partial / code
            folder.mkdir(exist_ok=True)
            destination = folder / f"{name}.csv"
            temporary = destination.with_suffix(".csv.part")
            rows = groups.get(args.securities[code], frame.iloc[:0])
            rows.to_csv(temporary, index=False, encoding="utf-8-sig")
            temporary.replace(destination)
        (markers / name).mkdir()
        print(f"Batch {start // args.batch_size + 1}/{len(starts)} | saved {name} CSVs", flush=True)

    # 修改点：七个接口均已保存后，将暂存批次原子提交为完整批次。
    def save_batch(start):
        (checkpoint / f"partial-{start}").rename(checkpoint / f"batch-{start}")
        del remaining[start]
        elapsed = time.monotonic() - started
        print(
            f"Saved stock batch {start // args.batch_size + 1}/{len(starts)} | "
            f"{submitted} requests, {submitted / elapsed:.2f} requests/s, {throttled} HTTP 429s",
            flush=True,
        )

    # 修改点：滚动补批，最多同时调度四个尚未完成的股票批次。
    max_active_batches = 4
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while unfinished or remaining:
            while unfinished and len(remaining) < max_active_batches:
                start = unfinished.popleft()
                batch = codes[start:start + args.batch_size]
                remaining[start] = set()
                partial = checkpoint / f"partial-{start}"
                for name, (_, options) in queries.items():
                    # 修改点：续跑只跳过有完成标记且逐股 CSV 齐全的接口。
                    marker = partial / ".interfaces" / name
                    if marker.is_dir():
                        files = [partial / code / f"{name}.csv" for code in batch]
                        if all(path.is_file() and path.stat().st_size > 0 for path in files):
                            print(f"Batch {start // args.batch_size + 1}/{len(starts)} | reused {name} CSVs", flush=True)
                            continue
                        marker.rmdir()
                    begin, end = args.begin, args.end
                    active = batch
                    if name in DAILY:
                        intervals = {
                            code: coverage.get(code, [begin, end]) for code in batch
                        }
                        active = [code for code, (first, last) in intervals.items() if first <= last]
                        if not active:
                            save_interface(start, name, pd.DataFrame(columns=options["field"]))
                            continue
                        begin = min(intervals[code][0] for code in active)
                        end = max(intervals[code][1] for code in active)
                    ids = [args.securities[code] for code in active]
                    ready.append((start, name, ids, begin, end, 0))
                    remaining[start].add(name)
                if not remaining[start]:
                    save_batch(start)

            now = time.monotonic()
            while delayed and delayed[0][0] <= now:
                ready.append(heapq.heappop(delayed)[2])
            while ready and len(pending) < args.workers and now >= cooldown:
                job = ready.popleft()
                start, name, ids, begin, end, attempt = job
                api, options = queries[name]
                future = executor.submit(request_raw, name, api, options, ids, begin, end)
                pending[future] = (job, time.monotonic())
                submitted += 1
                print(
                    f"Batch {start // args.batch_size + 1}/{len(starts)} | {name} | "
                    f"{len(ids)} stocks | {begin}-{end} | request {submitted} submitted",
                    flush=True,
                )

            wakeups = [delayed[0][0]] if delayed else []
            if ready and now < cooldown:
                wakeups.append(cooldown)
            timeout = max(0, min(wakeups) - now) if wakeups else None
            if not pending:
                time.sleep(timeout or 0)
                continue
            poll_interval = 30 if timeout is None else min(30, timeout)
            done, _ = wait(pending, timeout=poll_interval, return_when=FIRST_COMPLETED)
            if not done and poll_interval == 30:
                # 修改点：显示每个在途请求的批次、接口和等待时间。
                now = time.monotonic()
                waiting = []
                for job, sent_at in pending.values():
                    batch_start, source, *_ = job
                    waiting.append(f"Batch {batch_start // args.batch_size + 1} {source} {now-sent_at:.0f}s")
                print(
                    f"Waiting: {len(pending)} requests in flight, {len(ready)} queued, "
                    f"{len(delayed)} waiting to retry | " + "; ".join(waiting),
                    flush=True,
                )
            for future in done:
                job, _ = pending.pop(future)
                start, name, ids, begin, end, attempt = job
                try:
                    frame = future.result()
                except (GatewayError, IncompleteRead) as error:
                    # 修改点：退避由调度器计时，工作线程可以继续处理其他请求。
                    message = str(error)
                    status = re.match(r"网关返回 (429|500|502|503|504):", message)
                    # 修改点：HTTP 响应体未读完整时，只重试当前接口。
                    transient = isinstance(error, IncompleteRead) or message.startswith(
                        ("无法连接网关", "请求网关超时", "与网关通信失败")
                    )
                    if not (status or transient) or attempt >= args.retries:
                        raise
                    due = time.monotonic() + min(60, 5 * 2 ** min(attempt, 4))
                    if status and status[1] == "429":
                        cooldown = max(cooldown, due)
                        throttled += 1
                    heapq.heappush(delayed, (
                        due, next(sequence), (start, name, ids, begin, end, attempt + 1)
                    ))
                    print(
                        f"Batch {start // args.batch_size + 1}/{len(starts)} | {name} | "
                        f"{type(error).__name__}: {message} | retry {attempt + 1}/{args.retries}",
                        flush=True,
                    )
                    continue
                if not frame["secID"].isin(ids).all():
                    raise ValueError(f"{name} batch {start}: unexpected secID")

                print(
                    f"Batch {start // args.batch_size + 1}/{len(starts)} | {name} | "
                    f"{begin}-{end} | received {len(frame):,} rows",
                    flush=True,
                )
                save_interface(start, name, frame)
                del frame
                remaining[start].remove(name)
                if not remaining[start]:
                    save_batch(start)

    # 修改点：已提交 CSV 通过同卷硬链接发布，避免重新读取和写出数据。
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=args.raw.parent) as temp:
        staged = Path(temp) / "raw"
        staged.mkdir()
        for start in starts:
            for code in codes[start:start + args.batch_size]:
                source = checkpoint / f"batch-{start}" / code
                target = staged / code
                target.mkdir()
                for name in queries:
                    os.link(source / f"{name}.csv", target / f"{name}.csv")
        staged.rename(args.raw)
    print(f"Raw CSVs: {args.raw}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", nargs="+", help="Select trading codes from the stock master")
    parser.add_argument("--stock-master", choices=("AShareL", "AShareLSDE"), default="AShareLSDE")
    parser.add_argument("--stock-info-dir", type=Path, default=STOCK_INFO)
    parser.add_argument("--begin", type=day, required=True)
    parser.add_argument("--end", type=day, required=True)
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()

    if args.begin > args.end or args.batch_size < 1 or args.workers < 1 or args.retries < 0:
        parser.error("Expected begin <= end, positive batch size and workers, and nonnegative retries.")

    # 修改点：单股也走证券主表映射，保留历史证券的 secID。
    universe = master_stocks(args.stock_info_dir, args.stock_master)
    if args.stocks:
        if len(set(args.stocks)) != len(args.stocks):
            parser.error("--stocks requires unique codes.")
        missing = [code for code in args.stocks if code not in universe]
        if missing:
            parser.error(f"Codes missing from the stock master: {', '.join(missing)}")
        args.securities = {code: universe[code] for code in args.stocks}
    else:
        args.securities = universe

    args.listing_master = args.stock_info_dir / f"{args.stock_master}.parquet"
    fetch_batch(args)


if __name__ == "__main__":
    main()
