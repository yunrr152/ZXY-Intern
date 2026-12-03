"""Fetch a batch of stocks and write a subset of LX daily fields."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
import pandas as pd

CALENDAR = Path(__file__).resolve().parent / "zxy" / "ZXY_GEN_TIME_TRADEDAY" / "tradeDay.dat"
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
FLOAT64 = {"turnoverValue", "marketValue", "negMarketValue"}


FIELDS = {name + "N": source for name, source in PRICE.items()}
FIELDS.update(preCloseN="actPreClosePrice", turnoverValue="turnoverValue",
              dealAmount="dealAmount", tradeStatus="isOpen", PE_TTM="PE",
              PE="PE1", PB="PB")
DEFAULT_FIELDS = ["openN", "highN", "lowN", "closeN", "volumeN"]


def day(value):
    value = str(value).replace("-", "")
    return int(datetime.strptime(value, "%Y%m%d").strftime("%Y%m%d"))


def master_stocks(directory, table):
    # LX 日线使用交易代码命名，接口请求使用主表中的证券 ID。
    master = pd.read_parquet(directory / f"{table}.parquet", columns=["code", "secID"])
    rows = master.loc[master["code"].str.fullmatch(ASHARE_CODE, na=False)].drop_duplicates()
    if rows.empty or rows["secID"].isna().any() or rows["secID"].eq("").any():
        raise ValueError("Stock master has no usable A-share code/secID mapping")
    if rows["code"].duplicated().any() or rows["secID"].duplicated().any():
        raise ValueError("Stock master has an ambiguous code/secID mapping")
    return dict(rows.sort_values("code").itertuples(index=False, name=None))


def show_progress(stage, done, total, current=""):
    width = 24
    filled = width * done // total
    bar = "#" * filled + "-" * (width - filled)
    message = f"{stage} [{bar}] {done}/{total} ({done / total:.1%}) {current}"
    if sys.stderr.isatty():
        print("\r" + message.ljust(105), end="\n" if done == total else "",
              file=sys.stderr, flush=True)
    else:
        print(message.rstrip(), file=sys.stderr, flush=True)


def fetch(api, stocks, dates, fields, batch_size):
    columns = ["secID", "tradeDate", *(FIELDS[field] for field in fields)]
    months = dates // 100
    periods = np.unique(months)
    total = ((len(stocks) + batch_size - 1) // batch_size) * len(periods)
    done = 0
    frames = []
    for start in range(0, len(stocks), batch_size):
        batch = stocks[start:start + batch_size]
        for month in periods:
            show_progress("MktEqudGet", done, total, f"month {month}, stock {start + 1}-{start + len(batch)}")
            month_dates = dates[months == month]
            frame = api(
                secID=batch, ticker="", tradeDate="", isOpen="",
                beginDate=str(month_dates[0]), endDate=str(month_dates[-1]),
                field=columns, pandas="1",
            )
            if not isinstance(frame, pd.DataFrame):
                raise TypeError("MktEqudGet did not return a DataFrame")
            missing = set(columns) - set(frame.columns)
            if missing or not frame["secID"].isin(batch).all():
                raise ValueError(f"Invalid MktEqudGet response for {batch}, {month}; missing columns: {sorted(missing)}")
            frames.append(frame[columns])
            done += 1
    show_progress("MktEqudGet", done, total, "complete")

    raw = pd.concat(frames, ignore_index=True)
    raw["tradeDate"] = raw["tradeDate"].map(day).astype("int64")
    if raw.duplicated(["secID", "tradeDate"]).any():
        raise ValueError("MktEqudGet returned duplicate stock/date rows")
    return raw


def build(args, api):
    calendar = np.fromfile(args.calendar, dtype="<i4")
    if not calendar.size or np.any(calendar[1:] <= calendar[:-1]):
        raise ValueError("Expected a nonempty, strictly increasing trading calendar")
    dates = calendar[(calendar >= args.begin) & (calendar <= args.end)]
    if not dates.size:
        raise ValueError("No trading dates in the requested range")
    if args.output.exists():
        raise FileExistsError(args.output)

    raw = fetch(api, list(args.securities.values()), dates, args.fields, args.batch_size)
    codes = {sec_id: code for code, sec_id in args.securities.items()}
    returned = set(raw["secID"])
    missing = {code for code, sec_id in args.securities.items() if sec_id not in returned}
    if missing:
        raise ValueError(f"No daily quotes returned for: {', '.join(sorted(missing))}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".daily1202-", dir=args.output.parent) as temp:
        staged = Path(temp) / "output"
        staged.mkdir()
        raw.to_csv(staged / "unadjusted.csv", index=False, encoding="utf-8-sig")
        for done, (sec_id, records) in enumerate(raw.groupby("secID", sort=False)):
            show_progress("Writing DAT", done, len(codes), codes[sec_id])
            panel = records.set_index("tradeDate").reindex(dates)
            target = staged / codes[sec_id]
            target.mkdir()
            dates.tofile(target / "di.dat")
            for field in args.fields:
                values = pd.to_numeric(panel[FIELDS[field]], errors="raise")
                dtype = "<f8" if field in FLOAT64 else "<f4"
                values.to_numpy(dtype=dtype).tofile(target / f"{field}.dat")
        show_progress("Writing DAT", len(codes), len(codes), "complete")
        staged.rename(args.output)
    print(f"{len(args.securities)} stocks, {len(dates)} trading dates, {len(args.fields) + 1} DAT files per stock")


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


def raw_queries(*, full_fields=True):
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



    if not full_fields:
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


def quarterly_ranges(begin, end, frequency="Q"):
    first = pd.Period(str(begin), freq=frequency)
    if frequency == "2Q" and first.quarter % 2 == 0:
        first = pd.Period(first.start_time - pd.DateOffset(months=3), freq=frequency)
    last = pd.Period(str(end), freq=frequency)
    for quarter in pd.period_range(first, last, freq=frequency):
        start = int(quarter.start_time.strftime("%Y%m%d"))
        finish = int(quarter.end_time.strftime("%Y%m%d"))
        yield max(begin, start), min(end, finish)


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


def save_request(chunk, name, api, options, sec_ids, begin, end, retries):
    from client import GatewayError

    # 修改点：网关暂时不可用时等待并重发当前分片，成功后再写检查点。
    for attempt in range(retries + 1):
        try:
            frame = request_raw(name, api, options, sec_ids, begin, end)
            break
        except GatewayError as error:
            message = str(error)
            retryable = (
                message.startswith(("无法连接网关", "请求网关超时", "与网关通信失败"))
                or re.match(r"网关返回 (429|500|502|503|504):", message)
            )
            if not retryable or attempt == retries:
                raise
            delay = min(60, 5 * 2 ** min(attempt, 4))
            print(f"\nRetry {attempt + 1}/{retries} in {delay}s: {chunk.stem}",
                  file=sys.stderr, flush=True)
            time.sleep(delay)
    if "secID" not in frame or not frame["secID"].isin(sec_ids).all():
        raise ValueError(f"{name} {begin}-{end}: expected secID values from batch {sec_ids}")
    temporary = chunk.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(chunk)


def fetch_batch(args):
    if args.raw.exists():
        raise FileExistsError(args.raw)
    queries = raw_queries(full_fields=getattr(args, "full_fields", False))
    # 修改点：新任务可选择按股票批优先请求完整日期区间。
    if getattr(args, "adaptive", False):
        from basic_daily_adaptive import fetch_adaptive

        stock_info = getattr(args, "listing_master", STOCK_INFO / "AShareLSDE.parquet")
        return fetch_adaptive(args, queries, prepare_checkpoint, request_raw, stock_info)
    # 修改点：按季度拆分逐日接口，停牌、IPO 和股本保持原有查询区间。
    daily_sources = {"unadjusted", "adjusted", "limits", "st"}
    quarters = list(quarterly_ranges(args.begin, args.end))
    half_years = list(quarterly_ranges(args.begin, args.end, frequency="2Q"))
    use_half_year = getattr(args, "half_year_limits_st", False)
    ranges = {
        name: quarters if name in daily_sources else [(args.begin, args.end)]
        for name in queries
    }
    if use_half_year:
        ranges.update(limits=half_years, st=half_years)
    requests_per_batch = sum(map(len, ranges.values()))
    checkpoint = prepare_checkpoint(args, ranges, queries)
    saved = {path.name for path in checkpoint.glob("*.csv")}
    print(f"Checkpoint: {checkpoint} ({len(saved)} saved requests)", flush=True)
    with (
        tempfile.TemporaryDirectory(prefix=".fetch-batch-", dir=args.raw.parent) as temp,
        ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        staged = Path(temp) / "raw"
        staged.mkdir()
        codes = list(args.securities)
        total = ((len(codes) + args.batch_size - 1) // args.batch_size) * requests_per_batch
        done = len(saved)
        for start in range(0, len(codes), args.batch_size):
            batch = codes[start:start + args.batch_size]
            sec_ids = [args.securities[code] for code in batch]
            for stock in batch:
                (staged / stock).mkdir()

            # 修改点：每个接口一次接收一批 secID，再按股票写回原有的 CSV 布局。
            for name, (api, options) in queries.items():
                chunks = {
                    checkpoint / f"{start}-{name}-{begin}-{end}.csv": (begin, end)
                    for begin, end in ranges[name]
                }
                pending = {}
                current = f"{name} | stock {start + 1}-{start + len(batch)}"
                try:
                    # 修改点：并发提交缺失分片，各请求独立写入检查点。
                    if any(chunk.name not in saved for chunk in chunks):
                        show_progress("Fetching CSV", done, total, f"{current} | {args.workers} workers")
                    for chunk, (begin, end) in chunks.items():
                        if chunk.name not in saved:
                            future = executor.submit(
                                save_request, chunk, name, api, options, sec_ids, begin, end, args.retries
                            )
                            pending[future] = (begin, end)
                    for future in as_completed(pending):
                        future.result()
                        done += 1
                        begin, end = pending[future]
                        show_progress("Fetching CSV", done, total, f"{current} | saved {begin}-{end}")
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise

                # 按日期分片顺序合并，输出顺序与完成顺序无关。
                frames = [pd.read_csv(chunk, dtype=str, keep_default_na=False) for chunk in chunks]
                frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
                groups = {stock: rows for stock, rows in frame.groupby("secID", sort=False)}
                for stock in batch:
                    records = groups.get(args.securities[stock], frame.iloc[:0])
                    records.to_csv(staged / stock / f"{name}.csv", index=False, encoding="utf-8-sig")

        staged.rename(args.raw)
        show_progress("Fetching CSV", done, total, "complete")
    print(f"Raw CSVs: {args.raw}")


def main():
    batch_fetch = sys.argv[1:2] == ["fetch-batch"]
    parser = argparse.ArgumentParser(description=("Download seven raw CSVs per stock." if batch_fetch else __doc__),
                                     epilog=None if batch_fetch else "Use fetch-batch --help to download raw CSVs only.")
    universe = parser.add_mutually_exclusive_group(required=True)
    universe.add_argument("--stocks", nargs="+", help="e.g. 688001.XSHG 000001.XSHE")
    universe.add_argument("--stock-master", choices=("AShareL", "AShareLSDE"),
                          help="Current listed or historical mainland A-share universe")
    parser.add_argument("--stock-info-dir", type=Path, default=STOCK_INFO)
    parser.add_argument("--begin", type=day, required=True)
    parser.add_argument("--end", type=day, required=True)
    if batch_fetch:
        parser.prog += " fetch-batch"
        parser.add_argument("--raw", type=Path, required=True, help="New raw CSV root")
        parser.add_argument("--workers", type=int, help="Concurrent requests (adaptive: 8, legacy: 2)")
        parser.add_argument("--retries", type=int, default=4, help="Retries per temporary gateway failure (default: 4)")
        parser.add_argument("--adaptive", action="store_true",
                            help="Request full date ranges, checkpointing whole stock batches")
        parser.add_argument("--row-limit", type=int,
                            help="Confirmed gateway row limit for adaptive splitting")
        parser.add_argument("--full-fields", action="store_true",
                            help="Request all fields to resume a legacy checkpoint")
        parser.add_argument("--half-year-limits-st", action="store_true",
                            help="Request limits and ST in half-year ranges")
    else:
        parser.add_argument("--calendar", type=Path, default=CALENDAR)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--fields", nargs="+", choices=FIELDS, default=DEFAULT_FIELDS)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(sys.argv[2:] if batch_fetch else None)
    adaptive = batch_fetch and args.adaptive
    if args.batch_size is None:
        args.batch_size = 60 if adaptive else 20
    if batch_fetch and args.workers is None:
        args.workers = 8 if adaptive else 2
    if adaptive:
        if args.full_fields or args.half_year_limits_st:
            parser.error("--adaptive requires projected fields and full date ranges")
        args.listing_master = args.stock_info_dir / f"{args.stock_master or 'AShareLSDE'}.parquet"
    if batch_fetch and args.row_limit is not None and (not adaptive or args.row_limit < 1):
        parser.error("--row-limit requires --adaptive and a positive value")
    if args.begin > args.end or args.batch_size < 1:
        parser.error("Expected begin <= end and a positive batch size")
    if batch_fetch and args.workers < 1:
        parser.error("--workers must be a positive integer")
    if batch_fetch and args.retries < 0:
        parser.error("--retries must be nonnegative")
    if args.stock_master:
        args.securities = master_stocks(args.stock_info_dir, args.stock_master)
    else:
        if len(set(args.stocks)) != len(args.stocks) or any(
            not re.fullmatch(ASHARE_CODE, stock) for stock in args.stocks
        ):
            parser.error("Expected unique stock codes with XSHG or XSHE suffixes")
        args.securities = {stock: stock for stock in args.stocks}

    if batch_fetch:
        fetch_batch(args)
        return
    if len(set(args.fields)) != len(args.fields):
        parser.error("Expected unique fields")

    from client import DataAPI

    build(args, DataAPI.MktEqudGet)


if __name__ == "__main__":
    main()

