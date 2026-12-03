"""Build LX-compatible daily DAT files for one stock.

Run with --help. Fetch is explicit. Context needs only normalized ST and halt interval CSVs.
Build is offline. Source CSVs are scoped to the requested security.
"""

import argparse
from datetime import datetime
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "zxy" / "ZXY_STK_BASIC_DAILY"
CALENDAR = ROOT / "zxy" / "ZXY_GEN_TIME_TRADEDAY" / "tradeDay.dat"
#行情字段映射
PRICE = {"open": "openPrice", "high": "highestPrice", "low": "lowestPrice",
         "close": "closePrice", "preClose": "preClosePrice", "vwap": "vwap",
         "volume": "turnoverVol"}
FLOAT64 = {"turnoverValue", "marketValue", "negMarketValue"}

#日期转换
def day(value):
    value = str(value).replace("-", "")
    return int(datetime.strptime(value, "%Y%m%d").strftime("%Y%m%d"))

#获取原始数据
def fetch(args):
    from client import DataAPI

    args.raw.mkdir(parents=True, exist_ok=True)
    queries = {
        "unadjusted": (DataAPI.MktEqudGet, {"tradeDate": "", "isOpen": ""}),
        "adjusted": (DataAPI.MktEqudAdjAfGet, {"tradeDate": "", "isOpen": ""}),
        "limits": (DataAPI.MktLimitGet, {"tradeDate": "", "exchangeCD": "",
                                        "assetClass": ""}),
        "st": (DataAPI.SecSTGet, {}),
        "halt": (DataAPI.SecHaltGet, {}),
    }
    #循环调用API
    for name, (api, options) in queries.items():
        path = args.raw / f"{name}.csv"
        if path.exists():
            raise FileExistsError(path)
        frame = api(secID=args.stock, ticker="", beginDate=str(args.begin),
                    endDate=str(args.end), field="", pandas="1", **options)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name}: expected a DataFrame")
        frame.to_csv(path, index=False, encoding="utf-8-sig", mode="x")

#读取和标准化原始数据
def load(path, stock, columns):
    frame = pd.read_csv(path, dtype={"secID": str, "code": str})
    for key in ("code", "secID"): #防止混入其他股票数据
        if key in frame:
            if not frame[key].eq(stock).all():
                raise ValueError(f"{path}: expected rows for {stock} only")
            break
    date_key = "tradeDate" if "tradeDate" in frame else "di"
    missing = set(columns.values()) - set(frame)
    if missing or date_key not in frame:
        raise ValueError(f"{path}: missing fields {sorted(missing)} or date key")
    #字段重命名
    values = frame[list(columns.values())].rename(columns={v: k for k, v in columns.items()})
    values.index = pd.Index(frame[date_key].map(day), name="di")
    if values.index.has_duplicates:
        raise ValueError(f"{path}: duplicate trading dates")
    return values.apply(pd.to_numeric, errors="raise").sort_index()

#从起始到逐日，用于ST和停牌
def daily_interval_flags(path, stock, dates):
    intervals = pd.read_csv(path, dtype=str)
    for key in ("code", "secID"):
        if key in intervals and not intervals[key].eq(stock).all():
            raise ValueError(f"{path}: expected {stock} only")
    flags = np.zeros(len(dates), dtype=bool)
    for start, end in intervals[["startDate", "endDate"]].itertuples(index=False, name=None):
        first = day(start)
        last = 99991231 if pd.isna(end) else day(end)
        if first > last:
            raise ValueError(f"{path}: startDate after endDate")
        flags |= (dates >= first) & (dates <= last)
    return flags.astype(int)

#上市参考的前收盘价
def apply_listing_references(frame, traded, args):
    events = {}
    path = args.raw / "listing_events.csv"
    if path.is_file():
        records = pd.read_csv(path, dtype=str)
        for key in ("code", "secID"):
            if key in records and not records[key].eq(args.stock).all():
                raise ValueError(f"{path}: expected {args.stock} only")
        columns = ["eventDate", "eventType", "referencePrice"]
        for date, kind, price in records[columns].itertuples(index=False, name=None):
            date = day(date)
            if kind not in {"ipo", "relisting_no_issue", "transfer_no_issue"} or date in events:
                raise ValueError(f"{path}: invalid or duplicate listing event on {date}")
            events[date] = float(price)

    #通过命令行指定的发行价格
    if args.issue_price is not None:
        if args.list_date in events:
            raise ValueError("Provide the listing-day price once, via --issue-price or listing_events.csv")
        events[args.list_date] = args.issue_price
    #检查提前制作的上市表格，进行遍历，暂未制作该表格
    if args.list_date in traded.index and traded.loc[args.list_date] and args.list_date not in events:
        raise ValueError("Listing date requires --issue-price or an explicit listing_events.csv record")
    for date, price in events.items():
        if not np.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid listing reference on {date}")
        if date not in traded.index:
            continue
        if not traded.loc[date]:
            raise ValueError(f"No traded bar for listing event on {date}")
        factor = frame.at[date, "accumAdjFactorA"]
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(f"Invalid adjustment factor on listing event {date}")
        frame.at[date, "preCloseN"] = price
        frame.at[date, "returnReferenceN"] = price
        frame.at[date, "preCloseA"] = price * factor


#构建每日状态表
def context(args):
    """Build daily_context.csv from normalized, single-stock source CSVs."""
    dates = np.fromfile(args.calendar, dtype="<u4")
    #检查交易日历
    if not len(dates) or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("Calendar must contain increasing unique trading dates")
    result = pd.DataFrame({"di": dates[(dates >= args.begin) & (dates <= args.end)]})
    if result.empty:
        raise ValueError("The requested range has no calendar dates")
    for name in ("st", "halt"):
        result[name] = daily_interval_flags(
            args.raw / f"{name}_intervals.csv", args.stock, result["di"].to_numpy()
        )

    path = args.raw / "daily_context.csv"
    result.to_csv(path, index=False, encoding="utf-8-sig", mode="x")
    print(f"{path}: {len(result)} trading dates")

def ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.ne(0)))


def derive(args):
    dates = np.fromfile(args.calendar, dtype="<u4")
    if not dates.size or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("Calendar must contain increasing unique YYYYMMDD dates")
    #读取指定日期的数据
    index = pd.Index(dates[(dates >= args.begin) & (dates <= args.end)], name="di")
    if not len(index):
        raise ValueError("The requested range has no calendar dates")
    #行情字段映射
    fields_n = {name + "N": vendor for name, vendor in PRICE.items()}
    fields_n.update(preCloseN="actPreClosePrice", returnReferenceN="preClosePrice",
                    turnoverValue="turnoverValue", dealAmount="dealAmount",
                    tradeStatus="isOpen", marketValue="marketValue",
                    negMarketValue="negMarketValue", PE_TTM="PE", PE="PE1", PB="PB")
    fields_a = {name + "A": vendor for name, vendor in PRICE.items()}
    fields_a["accumAdjFactorA"] = "accumAdjFactor"

    #加载四类数据
    unadjusted = load(args.raw / "unadjusted.csv", args.stock, fields_n)
    adjusted = load(args.raw / "adjusted.csv", args.stock, fields_a)
    limits = load(args.raw / "limits.csv", args.stock,
                  {"limitUpPriceN": "limitUpPrice", "limitDownPriceN": "limitDownPrice"})
    extra_names = ('st', 'halt')
    extra = load(args.raw / "daily_context.csv", args.stock, {name: name for name in extra_names})
    #以交易日历为基准进行对齐，方便后续进行所有股票的日频数据
    bars = unadjusted.reindex(index)
    listed = (index >= args.list_date) & (index < args.delist_date)
    #检查St数据和停牌数据并且对齐
    status = extra.reindex(index)
    if status.loc[listed, ["st", "halt"]].isna().any().any():
        raise ValueError("Missing daily ST/halt flags on listed dates")
    if not status[["st", "halt"]].stack().isin([0, 1]).all():
        raise ValueError("ST/halt flags must be 0 or 1")
    if not bars["tradeStatus"].dropna().isin([0, 1]).all():
        raise ValueError("isOpen must be 0 or 1")
    #股票上市+缺失行情数据+没有说明停牌 = 数据问题
    unexplained = listed & bars["tradeStatus"].isna() & status["halt"].ne(1)
    if unexplained.any():
        raise ValueError(f"Missing unadjusted bar on {index[unexplained][0]}")
    traded = bars["tradeStatus"].eq(1)
    if (traded & ~index.isin(adjusted.index)).any():
        raise ValueError("Missing adjusted rows on actual trading dates")
    bars["tradeStatus"] = bars["tradeStatus"].fillna(0)
    #合并所有数据：未复权行情+后复权行情+涨跌停价格+股票状态，辅助数据
    frame = bars.join(adjusted.reindex(index)).join(limits.reindex(index)).join(status)
    
    #处理复权因子
    factors = adjusted["accumAdjFactorA"].dropna()
    anchor = args.anchor_factor
    if anchor is None and not factors.empty:
        anchor = factors.iloc[-1]
    if anchor is None or not np.isfinite(anchor) or anchor <= 0:
        raise ValueError("Provide a positive final adjustment factor")
    frame["accumAdjFactorB"] = frame["accumAdjFactorA"] / anchor #用户输入的复权基准因子或者最后一个有效复权因子进行标准化
    
    apply_listing_references(frame, traded, args)

    #金融指标
    frame["ret1d"] = ((ratio(frame["closeN"], frame.pop("returnReferenceN")) - 1) * 100).round(2)
    close = frame["closeN"].astype("float64")
    price = close.where(close.gt(0) & np.isfinite(close))
    frame["sharesAll"] = ratio(frame["marketValue"], price)
    frame["freeShares"] = ratio(frame["negMarketValue"], price)
    free_shares = frame["freeShares"].where(frame["freeShares"].gt(0))
    frame["turn"] = np.rint(ratio(frame["volumeN"], free_shares) * 10000)
    float_value = frame["negMarketValue"].where(frame["negMarketValue"].gt(0))
    frame["freeTurn"] = ratio(frame["turnoverValue"], float_value) * 10000
    #计算涨跌停
    upper, lower = frame["limitUpPriceN"], frame["limitDownPriceN"]
    close = frame["closeN"]
    hit = (traded & upper.gt(0) & lower.gt(0)
           & (close.sub(upper).abs().le(upper * 0.0001)
              | close.sub(lower).abs().le(lower * 0.0001)))
    frame["MaxAndDown"] = hit.astype(int)
    frame["oneTypeMaxAndDown"] = (hit & frame["highN"].sub(frame["lowN"]).le(0.001)).astype(int)
    #将上市满一年之后的日期标记为有效
    frame["valid"] = (index.isin(unadjusted.index) & (index > args.list_date + 10000)).astype(int)
    frame["ii"] = int(args.stock.split(".")[0])
    frame["di"] = index
    return frame


def build(args):
    frame = derive(args)
    output = args.output / args.stock
    if output.exists():
        raise FileExistsError(output)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".daily-", dir=args.output) as temp:
        staged = Path(temp) / args.stock
        staged.mkdir()
        for name, values in frame.items():
            dtype = "<i4" if name == "di" else "<f8" if name in FLOAT64 else "<f4"
            values.to_numpy(dtype=dtype).tofile(staged / f"{name}.dat")
        staged.rename(output)
    print(f"{output}: {len(frame)} dates, {len(frame.columns)} fields")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("fetch", fetch), ("context", context), ("build", build)):
        command = commands.add_parser(name)
        command.set_defaults(run=run)
        command.add_argument("--stock", required=True, help="例如 688001.XSHG")
        command.add_argument("--begin", type=day, required=True)
        command.add_argument("--end", type=day, required=True)
        command.add_argument("--raw", type=Path, required=True, help="单只股票的原始 CSV 目录")
    commands.choices["context"].add_argument("--calendar", type=Path, default=CALENDAR)
    offline = commands.choices["build"]
    offline.add_argument("--calendar", type=Path, default=CALENDAR)
    offline.add_argument("--output", type=Path, default=OUTPUT)
    offline.add_argument("--list-date", type=day, required=True)
    offline.add_argument("--delist-date", type=day, default=99991231)
    offline.add_argument("--issue-price", type=float, help="IPO issue price; use listing_events.csv for verified non-IPO events")
    offline.add_argument("--anchor-factor", type=float,
                         help="原快照末个有效因子；省略则用输入后复权 CSV 的末个有效因子")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{6}\.(XSHG|XSHE)", args.stock):
        parser.error("--stock 必须是沪深六位股票代码加交易所后缀")
    if args.begin > args.end:
        parser.error("--begin 必须早于或等于 --end")
    args.run(args)


if __name__ == "__main__":
    main()

