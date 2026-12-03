"""Whole-range requests with batch-level checkpoints."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, timedelta
from pathlib import Path
import heapq
from itertools import count
import os
import re
import tempfile
import time

import pandas as pd


DAILY = {"unadjusted", "adjusted", "limits", "st"}


def fetch_adaptive(args, queries, prepare_checkpoint, request_raw, stock_info):
    from client import GatewayError

    if args.raw.exists():
        raise FileExistsError(args.raw)
    row_limit = getattr(args, "row_limit", None)
    if row_limit is not None and row_limit < 1:
        raise ValueError("row_limit must be positive")
    if any(not options.get("field") for _, options in queries.values()):
        raise ValueError("Adaptive downloads require the BasicDaily field whitelist.")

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
        "row_limit": row_limit,
        "coverage": coverage,
    }
    checkpoint = prepare_checkpoint(args, config, queries)
    codes = list(args.securities)
    starts = list(range(0, len(codes), args.batch_size))
    unfinished = [start for start in starts if not (checkpoint / f"batch-{start}").is_dir()]

    # 修改点：不同批次和接口共享线程池，最多保留两个未落盘批次。
    if row_limit is None:
        print("No confirmed row limit configured; silent truncation cannot be detected.", flush=True)
    started = time.monotonic()
    submitted = throttled = 0
    completed_batches = len(starts) - len(unfinished)
    print(f"Stock batches already saved: {completed_batches}/{len(starts)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index in range(0, len(unfinished), 2):
            states = {}
            ready = deque()
            for start in unfinished[index:index + 2]:
                batch = codes[start:start + args.batch_size]
                states[start] = {name: [] for name in queries}
                for name in queries:
                    begin, end = args.begin, args.end
                    active = batch
                    if name in DAILY:
                        intervals = {
                            code: coverage.get(code, [begin, end]) for code in batch
                        }
                        active = [code for code, (first, last) in intervals.items() if first <= last]
                        if not active:
                            continue
                        begin = min(intervals[code][0] for code in active)
                        end = max(intervals[code][1] for code in active)
                    ids = [args.securities[code] for code in active]
                    ready.append((start, name, ids, begin, end, 0))

            pending = {}
            delayed = []
            sequence = count()
            cooldown = 0.0
            while ready or pending or delayed:
                now = time.monotonic()
                while delayed and delayed[0][0] <= now:
                    ready.append(heapq.heappop(delayed)[2])
                while ready and len(pending) < args.workers and now >= cooldown:
                    job = ready.popleft()
                    start, name, ids, begin, end, attempt = job
                    api, options = queries[name]
                    future = executor.submit(request_raw, name, api, options, ids, begin, end)
                    pending[future] = job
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
                done, _ = wait(pending, timeout=min(30, timeout) if timeout is not None else 30, return_when=FIRST_COMPLETED)
                if not done:
                    print(
                        f"Waiting: {len(pending)} requests in flight, {len(ready)} queued, "
                        f"{len(delayed)} waiting to retry",
                        flush=True,
                    )
                for future in done:
                    start, name, ids, begin, end, attempt = pending.pop(future)
                    try:
                        frame = future.result()
                    except GatewayError as error:
                        # 修改点：退避由调度器计时，工作线程可以继续处理其他请求。
                        message = str(error)
                        status = re.match(r"网关返回 (429|500|502|503|504):", message)
                        transient = message.startswith(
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
                        print(f"{name} batch {start}: retry {attempt + 1}/{args.retries}", flush=True)
                        continue
                    if not frame["secID"].isin(ids).all():
                        raise ValueError(f"{name} batch {start}: unexpected secID")

                    # 修改点：只在达到配置的行数上限时二分，先拆日期，再拆证券。
                    if row_limit is not None and len(frame) >= row_limit:
                        if name in DAILY and begin < end:
                            first = date.fromisoformat(str(begin))
                            last = date.fromisoformat(str(end))
                            middle = first + (last - first) // 2
                            mid = int(middle.strftime("%Y%m%d"))
                            following = int((middle + timedelta(days=1)).strftime("%Y%m%d"))
                            ready.extend([
                                (start, name, ids, begin, mid, 0),
                                (start, name, ids, following, end, 0),
                            ])
                        elif len(ids) > 1:
                            mid = len(ids) // 2
                            ready.extend([
                                (start, name, ids[:mid], begin, end, 0),
                                (start, name, ids[mid:], begin, end, 0),
                            ])
                        else:
                            raise ValueError(f"{name} {ids[0]} {begin}-{end}: row limit still reached")
                    else:
                        states[start][name].append((begin, frame))
                        print(
                            f"Batch {start // args.batch_size + 1}/{len(starts)} | {name} | "
                            f"{begin}-{end} | received {len(frame):,} rows",
                            flush=True,
                        )

            # 修改点：整批收齐后，每只股票每个接口只写一次 CSV，再原子提交该批。
            for start, results in states.items():
                batch = codes[start:start + args.batch_size]
                with tempfile.TemporaryDirectory(prefix=".writing-", dir=checkpoint) as temp:
                    staged = Path(temp) / "batch"
                    staged.mkdir()
                    for code in batch:
                        (staged / code).mkdir()
                    for name, frames in results.items():
                        fields = queries[name][1]["field"]
                        ordered = [frame for _, frame in sorted(frames, key=lambda item: item[0])]
                        frame = pd.concat(ordered, ignore_index=True) if ordered else pd.DataFrame(columns=fields)
                        groups = {sec_id: rows for sec_id, rows in frame.groupby("secID", sort=False)}
                        for code in batch:
                            rows = groups.get(args.securities[code], frame.iloc[:0])
                            rows.to_csv(staged / code / f"{name}.csv", index=False, encoding="utf-8-sig")
                    staged.rename(checkpoint / f"batch-{start}")
                elapsed = time.monotonic() - started
                print(
                    f"Saved stock batch {start // args.batch_size + 1}/{len(starts)} | "
                    f"{submitted} requests, {submitted / elapsed:.2f} requests/s, {throttled} HTTP 429s",
                    flush=True,
                )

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
