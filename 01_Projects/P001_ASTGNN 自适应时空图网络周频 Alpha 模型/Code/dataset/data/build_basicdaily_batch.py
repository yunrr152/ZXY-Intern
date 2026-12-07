"""Build EquShare daily DAT files from existing per-stock CSVs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

import Basic_Daily_EquShare as equshare


REQUIRED_CSVS = (
    "unadjusted.csv", "adjusted.csv", "limits.csv", "st.csv",
    "halt.csv", "ipo.csv", "equ_share.csv",
)
MASTER = equshare.ROOT / "zxy" / "ZXY_STK_INFO_AH" / "AShareLSDE.parquet"


OLD_CODE = "000043.XSHE"
NEW_CODE = "001914.XSHE"
# 修改点：换码生效日归新代码，旧代码仅保留此前的数据。
SWITCH_DATE = 20191216


def split_code_history(history, code):
    before_switch = history["di"].lt(SWITCH_DATE)
    keep = before_switch if code == OLD_CODE else ~before_switch
    result = history.copy()
    # 修改点：保留统一日历，代码生效区间外的行情和衍生字段填 NaN，状态标记填 0。
    fields = result.columns.difference(["di", "ii", "st", "halt", "valid"])
    result.loc[~keep, fields] = float("nan")
    result.loc[~keep, ["st", "halt"]] = 0
    # 修改点：换码生效区间外的 valid 按 LX 口径留空。
    result.loc[~keep, "valid"] = float("nan")
    # 修改点：股票数字代码按输出目录的交易代码生成。
    result["ii"] = int(code.split(".")[0])
    return result


# 修改点：模块级工作函数可由 Windows 子进程调用，换码股票共享一次派生计算。
def build_group(entries):
    continuous_history = None
    context_ready = False
    results = []
    for stock, job in entries:
        switched = stock in (OLD_CODE, NEW_CODE)
        try:
            job.list_date = equshare.day(job.list_date)
            job.delist_date = 99991231 if pd.isna(job.delist_date) else equshare.day(job.delist_date)
            # 同一原始目录只生成一次 context，换码股票共享。
            if not context_ready:
                rebuild = getattr(job, "rebuild_context", False)
                if rebuild or not (job.raw / "daily_context.csv").is_file():
                    equshare.context(job, replace=rebuild)
                context_ready = True
            if switched:
                if continuous_history is None:
                    # 修改点：先按最新基准归一整段连续历史，再给两个代码分别写出。
                    continuous_history = equshare.derive(job)
                equshare.write_daily(split_code_history(continuous_history, stock), job.output, stock)
            else:
                equshare.build(job)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            results.append((stock, str(exc)))
        else:
            results.append((stock, None))
    return results


# 修改点：由主进程统一打印进度并汇总失败股票。
def report_results(groups, total):
    failures = []
    completed = 0
    for group in groups:
        for stock, error in group:
            completed += 1
            print(f"[{completed}/{total}] {stock}", flush=True)
            if error is not None:
                failures.append(stock)
                print(f"{stock}: {error}", file=sys.stderr, flush=True)
    return failures


def rebuild_valuation(stock, raw_root, output_root, calendar):
    output = output_root / stock
    switched = stock in (OLD_CODE, NEW_CODE)
    raw = raw_root / (NEW_CODE if switched else stock)
    sec_id = OLD_CODE if switched else stock
    try:
        dates = np.fromfile(output / "di.dat", dtype="<i4")
        values = np.fromfile(output / "marketValue.dat", dtype="<f8")
        if not len(dates) or len(dates) != len(values) or np.any(dates[1:] <= dates[:-1]):
            raise ValueError("Invalid dates or mismatched marketValue.dat length")
        market_value = pd.Series(values, index=dates)
        trading_history = market_value
        if stock == NEW_CODE and (output_root / OLD_CODE / "marketValue.dat").is_file():
            old = output_root / OLD_CODE
            old_dates = np.fromfile(old / "di.dat", dtype="<i4")
            old_values = np.fromfile(old / "marketValue.dat", dtype="<f8")
            if len(old_dates) != len(old_values) or np.any(old_dates[1:] <= old_dates[:-1]):
                raise ValueError(f"{OLD_CODE}: invalid dates or mismatched marketValue.dat length")
            # The new code can carry forward valid TTM from before the code switch.
            trading_history = market_value.combine_first(pd.Series(old_values, index=old_dates))
        income = equshare.financial_denominators(
            raw / "fdmt_is.csv", sec_id, trading_history.index, "NIncomeAttrP",
            calendar=calendar, market_value=trading_history
        ).reindex(market_value.index)
        equity = equshare.financial_denominators(
            raw / "fdmt_bs.csv", sec_id, market_value.index, "TEquityAttrP", calendar=calendar
        )
        with TemporaryDirectory(prefix=".valuation-", dir=output) as staging:
            staged = Path(staging)
            for field, denominator in income.join(equity).items():
                equshare.ratio(market_value, denominator).to_numpy(dtype="<f4").tofile(staged / f"{field}.dat")
            for field in ("PB", "PE", "PE_TTM"):
                (staged / f"{field}.dat").replace(output / f"{field}.dat")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return [(stock, str(exc))]
    return [(stock, None)]


def rebuild_valuations(args, parser):
    if not args.output.is_dir():
        parser.error("--valuations-only requires an existing --output DAT directory")
    if args.rebuild_context or args.missing_only:
        parser.error("--valuations-only cannot be combined with --rebuild-context or --missing-only")
    stocks = sorted(
        folder.name for folder in args.output.iterdir()
        if folder.is_dir() and (folder / "di.dat").is_file()
    )[:args.limit]
    if not stocks:
        parser.error("No stock directories containing di.dat")
    try:
        calendar = equshare.read_trading_calendar(args.calendar)
    except (ValueError, OSError) as exc:
        parser.error(f"Invalid --calendar: {exc}")
    worker = partial(rebuild_valuation, raw_root=args.raw, output_root=args.output, calendar=calendar)
    workers = min(args.workers, len(stocks))
    if workers == 1:
        failures = report_results(map(worker, stocks), len(stocks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            failures = report_results(executor.map(worker, stocks), len(stocks))
    print(f"Rebuilt valuations for {len(stocks) - len(failures)}/{len(stocks)} stocks. Output: {args.output.resolve()}")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Root containing one CSV directory per stock")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--valuations-only", action="store_true",
                        help="Rebuild PB, PE and PE_TTM in the existing --output DAT directory")
    parser.add_argument("--stock-master", type=Path, default=MASTER)
    parser.add_argument("--calendar", type=Path, default=equshare.CALENDAR)
    parser.add_argument("--begin", type=equshare.day, default=20060104)
    parser.add_argument("--end", type=equshare.day, default=20261117)
    parser.add_argument("--limit", type=int, help="Build at most this many eligible stocks")
    parser.add_argument("--rebuild-context", action="store_true",
                        help="Regenerate daily_context.csv for stocks being built")
    parser.add_argument("--missing-only", action="store_true", help="Build only stocks with no output directory")
    # 修改点：默认串行，可通过 --workers 开启多进程。
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.begin > args.end or (args.limit is not None and args.limit < 1):
        parser.error("Expected begin <= end and a positive limit")
    if not args.raw.is_dir():
        parser.error("Check --raw path")
    if args.raw.resolve() == args.output.resolve():
        parser.error("--output must differ from --raw")
    if args.valuations_only:
        return rebuild_valuations(args, parser)
    if not args.calendar.is_file() or not args.stock_master.is_file():
        parser.error("Check --calendar and --stock-master paths")

    master = pd.read_parquet(args.stock_master, columns=["code", "secID", "listDate", "delistDate"])
    master = master.loc[master["code"].eq(master["secID"]) | master["code"].isin([OLD_CODE, NEW_CODE])].drop_duplicates().set_index("code")
    if master.index.has_duplicates:
        parser.error("Stock master contains conflicting listing dates for the same code")
    folders = sorted(path for path in args.raw.iterdir() if path.is_dir())
    # 修改点：换码前后共用新代码目录中的连续历史及原证券 ID。
    continuous_raw = args.raw / NEW_CODE
    eligible = [
        path for path in folders
        if path.name in master.index and all(((continuous_raw if path.name in (OLD_CODE, NEW_CODE) else path) / name).is_file()
               for name in REQUIRED_CSVS)
    ]
    selected = eligible[:args.limit]
    if not selected:
        parser.error("No stock folders with a matching master entry and all seven CSV files")

    print(f"Selected {len(selected)} of {len(eligible)} eligible folders ({len(folders)} stock folders found)", flush=True)
    if args.missing_only:
        # 先固定本批范围，再跳过已生成的股票，避免补跑时选到下一批。
        existing = [path for path in selected if (args.output / path.name).exists()]
        incomplete = [
            path.name for path in existing
            if len(list((args.output / path.name).glob("*.dat"))) != 38
        ]
        if incomplete:
            parser.error("Existing incomplete outputs must be moved before retrying: " + ", ".join(incomplete))
        selected = [path for path in selected if not (args.output / path.name).exists()]
        print(f"Skipped {len(existing)} existing outputs; {len(selected)} stocks to build", flush=True)
        if not selected:
            return 0

    # 修改点：主进程固定选股范围，再按原始数据目录分组后分发任务。
    jobs = {}
    for folder in selected:
        stock = folder.name
        switched = stock in (OLD_CODE, NEW_CODE)
        raw = continuous_raw if switched else folder
        info = master.loc[NEW_CODE if switched else stock]
        job = SimpleNamespace(
            stock=info["secID"], raw=raw, output=args.output,
            calendar=args.calendar, begin=args.begin, end=args.end,
            rebuild_context=args.rebuild_context,
            anchor_factor=None, list_date=info["listDate"], delist_date=info["delistDate"],
        )
        jobs.setdefault(raw, []).append((stock, job))

    workers = min(args.workers, len(jobs))
    if workers == 1:
        failures = report_results(map(build_group, jobs.values()), len(selected))
    else:
        print(f"Building with {workers} worker processes", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            failures = report_results(executor.map(build_group, jobs.values()), len(selected))

    built = len(selected) - len(failures)
    print(f"Built {built}/{len(selected)} stocks. Output: {args.output.resolve()}")
    if failures:
        print("Failed: " + ", ".join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())

