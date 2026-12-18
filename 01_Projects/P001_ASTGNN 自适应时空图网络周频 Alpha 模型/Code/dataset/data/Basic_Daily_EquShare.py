"""Build LX-compatible daily DAT files for one stock.

Fetch saves raw CSVs including historical share capital. Context reads st.csv and halt.csv.
Build computes market values from effective shares.
Build is offline. Source CSVs are scoped to the requested security.
"""

import argparse
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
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
FLOAT64 = {"turnoverValue", "marketValue", "negMarketValue", "freeShares", "sharesAll"}

#日期转换
def day(value):
    value = str(value).replace("-", "")
    return int(datetime.strptime(value, "%Y%m%d").strftime("%Y%m%d"))

# 定义单股和批量下载使用的七个接口及日期参数。
def raw_queries():
    from client import DataAPI

    return {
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



def request_raw(name, api, options, sec_id, args):
    params = {"beginDate": str(args.begin), "endDate": str(args.end), **options}
    frame = api(secID=sec_id, ticker="", field="", pandas="1", **params)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name}: expected a DataFrame")
    return frame


def fetch(args):
    args.raw.mkdir(parents=True, exist_ok=True)
    for name, (api, options) in raw_queries().items():
        path = args.raw / f"{name}.csv"
        if path.exists():
            raise FileExistsError(path)
        frame = request_raw(name, api, options, args.stock, args)
        frame.to_csv(path, index=False, encoding="utf-8-sig", mode="x")


def fetch_batch(args):
    if args.raw.exists():
        raise FileExistsError(args.raw)
    queries = raw_queries()
    args.raw.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fetch-batch-", dir=args.raw.parent) as temp:
        staged = Path(temp) / "raw"
        staged.mkdir()
        for start in range(0, len(args.stocks), args.batch_size):
            batch = args.stocks[start:start + args.batch_size]
            for stock in batch:
                (staged / stock).mkdir()

            # 修改点：每个接口一次接收一批 secID，再按股票写回原有的 CSV 布局。
            for name, (api, options) in queries.items():
                frame = request_raw(name, api, options, batch, args)
                if "secID" not in frame or not frame["secID"].isin(batch).all():
                    raise ValueError(f"{name}: expected secID values from batch {batch}")
                groups = {stock: rows for stock, rows in frame.groupby("secID", sort=False)}
                for stock in batch:
                    records = groups.get(stock, frame.iloc[:0])
                    records.to_csv(staged / stock / f"{name}.csv", index=False, encoding="utf-8-sig")

            print(f"Fetched {min(start + len(batch), len(args.stocks))}/{len(args.stocks)} stocks", flush=True)
        staged.rename(args.raw)
    print(f"Raw CSVs: {args.raw}")


#读取和标准化原始数据
def load(path, stock, columns, price_text=None):
    dtypes = {"secID": str, "code": str}
    if price_text:
        dtypes.update(dict.fromkeys(price_text, str))
    frame = pd.read_csv(path, dtype=dtypes)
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
    # 修改点：只有表头的 CSV 也使用数值类型，按日历补齐后保留 NaN。
    if values.empty:
        values = values.astype("float64")
        for name in (price_text or {}).values():
            values[name] = pd.Series(index=values.index, dtype=object)
        return values
    numeric = values.apply(pd.to_numeric, errors="raise")
    for source, name in (price_text or {}).items():
        numeric[name] = frame[source].to_numpy()
    return numeric.sort_index()

# 读取原始状态 CSV，并校验所有记录都属于目标股票。
def load_status_source(path, stock):
    records = pd.read_csv(path, dtype=str)
    if not records["secID"].eq(stock).all():
        raise ValueError(f"{path}: expected {stock} only")
    return records


# 单独的 S（尚未完成股改）和单独的 * 均按非 ST 处理。
# *ST 和 S*ST 仍按 ST 处理。
def daily_st_flags(path, stock, dates):
    records = load_status_source(path, stock)
    trade_dates = records["tradeDate"].map(day)
    status = records["STflg"].str.strip()
    is_st = status.notna() & ~status.isin(["", "0", "S", "*"])
    return np.isin(dates, trade_dates[is_st]).astype(int)


# 按停牌时间段覆盖的日期打标，包含起止日，盘中停牌也计入。
def daily_halt_flags(path, stock, dates):
    records = load_status_source(path, stock)
    starts = pd.to_datetime(records["haltBeginTime"], errors="raise")
    ends = pd.to_datetime(records["haltEndTime"], errors="raise")
    if starts.isna().any() or (ends < starts).any():
        raise ValueError(f"{path}: invalid halt interval")

    flags = np.zeros(len(dates), dtype=bool)
    for start, end in zip(starts, ends):
        first = int(start.strftime("%Y%m%d"))
        last = 99991231 if pd.isna(end) else int(end.strftime("%Y%m%d"))
        flags |= (dates >= first) & (dates <= last)
    return flags.astype(int)


#上市参考的前收盘价
def apply_listing_references(frame, traded, args):
    date = args.list_date
    if date not in traded.index or not traded.loc[date]:
        return

    # 修改点：上市首日参考价统一取自 fetch 保存的 IPO 发行记录。
    ipo_path = args.raw / "ipo.csv"
    if not ipo_path.is_file():
        raise ValueError(f"{ipo_path}: missing IPO data; run fetch")
    ipo = pd.read_csv(ipo_path, dtype=str)
    completed = ipo.loc[ipo["secID"].eq(args.stock) & pd.to_numeric(
        ipo["eventProcessCD"], errors="raise"
    ).eq(9)].dropna(subset=["listDate"])
    matches = completed.loc[completed["listDate"].map(day).eq(date)]
    # 修改点：IPO 无匹配时，只有两种未复权参考价一致、后复权参考价与因子相符才回退。
    if matches.empty:
        actual, reference, adjusted, factor = frame.loc[
            date, ["preCloseN", "returnReferenceN", "preCloseA", "accumAdjFactorA"]
        ].to_numpy(dtype=float)
        values = (actual, reference, adjusted, factor)
        if (np.isfinite(values).all() and all(value > 0 for value in values)
                and np.isclose(actual, reference, rtol=1e-6, atol=0)
                and np.isclose(adjusted, actual * factor, rtol=1e-6, atol=0.005)):
            return
    if len(matches) != 1:
        raise ValueError(f"{ipo_path}: expected one listed IPO record for {args.stock} on {date}")

    issue_price = matches["issuePrice"].iloc[0]
    # 修改点：IPO 行存在但发行价缺失时，沿用行情提供的有效首日参考价。
    if pd.isna(issue_price):
        references = frame.loc[date, ["preCloseN", "returnReferenceN", "preCloseA"]].to_numpy(dtype=float)
        if (np.isfinite(references) & (references > 0)).all():
            return
        raise ValueError(f"{ipo_path}: missing issuePrice and invalid market references on {date}")
    price = float(issue_price)
    if not np.isfinite(price) or price <= 0:
        raise ValueError(f"{ipo_path}: invalid issuePrice on {date}")
    factor = frame.at[date, "accumAdjFactorA"]
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f"Invalid adjustment factor on IPO date {date}")
    frame.at[date, "preCloseN"] = price
    frame.at[date, "returnReferenceN"] = price
    frame.at[date, "returnReferenceText"] = str(price)
    frame.at[date, "preCloseA"] = price * factor


#构建每日状态表
def context(args, *, replace=False):
    """Build daily_context.csv directly from the single-stock API CSVs."""
    dates = np.fromfile(args.calendar, dtype="<u4")
    #检查交易日历
    if not len(dates) or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("Calendar must contain increasing unique trading dates")
    result = pd.DataFrame({"di": dates[(dates >= args.begin) & (dates <= args.end)]})
    if result.empty:
        raise ValueError("The requested range has no calendar dates")
    # 直接从原始 ST 和停牌 CSV 生成与交易日历对齐的逐日标志。
    trading_dates = result["di"].to_numpy()
    result["st"] = daily_st_flags(args.raw / "st.csv", args.stock, trading_dates)
    result["halt"] = daily_halt_flags(args.raw / "halt.csv", args.stock, trading_dates)

    path = args.raw / "daily_context.csv"
    # 修改点：重建成功后再原子替换旧 context 文件。
    if replace:
        with tempfile.TemporaryDirectory(prefix=".context-", dir=args.raw) as temp:
            staged = Path(temp) / path.name
            result.to_csv(staged, index=False, encoding="utf-8-sig")
            staged.replace(path)
    else:
        result.to_csv(path, index=False, encoding="utf-8-sig", mode="x")
    print(f"{path}: {len(result)} trading dates")

def ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.ne(0)))

#
def free_turn(turnover_value, free_market_value):
    positive_value = free_market_value.where(free_market_value.gt(0))
    fraction = ratio(turnover_value, positive_value).astype("float32")
    return fraction * np.float32(10000)


def effective_shares(path, stock, dates):
    shares = pd.read_csv(path, dtype={"secID": str, "changeDate": str})
    if not shares["secID"].eq(stock).all():
        raise ValueError(f"{path}: expected rows for {stock} only")
    shares["changeDate"] = shares["changeDate"].map(day).astype(dates.dtype)
    fields = {"totalShares": "sharesAll", "nonrestfloatA": "freeShares"}
    shares = shares[["changeDate", *fields]].rename(columns=fields)
    if shares["changeDate"].duplicated().any():
        raise ValueError(f"{path}: duplicate changeDate; resolve the source records first")
    for field in fields.values():
        shares[field] = pd.to_numeric(shares[field], errors="raise").astype("float64")
        # 修改点：空流通股本保留 NaN，负数和无穷值仍报错。
        values = shares[field].dropna() if field == "freeShares" else shares[field]
        if (~np.isfinite(values) | values.lt(0)).any():
            raise ValueError(f"{path}: invalid {field}")
    # 修改点：股本从 changeDate 当天生效，匹配最近的已生效记录。
    return pd.merge_asof(
        pd.DataFrame({"di": dates}),
        shares.rename(columns={"changeDate": "di"}).sort_values("di"),
        on="di",
    ).set_index("di")



def daily_return(close_text, reference_text):
    quantum = Decimal("0.01")
    result = np.full(len(close_text), np.nan)
    for i, (close, reference) in enumerate(zip(close_text, reference_text)):
        if pd.isna(close) or pd.isna(reference):
            continue
        close, reference = Decimal(str(close)), Decimal(str(reference))
        if close.is_finite() and reference.is_finite() and reference:
            percent = (close / reference - 1) * 100
            result[i] = float(percent.quantize(quantum, rounding=ROUND_HALF_UP))
    # Quantize the fractional return to float32 before converting back to percent.
    fractional_return = (result / 100).astype("float32")
    return fractional_return * np.float32(100)


def read_trading_calendar(path):
    dates = np.fromfile(path, dtype="<u4")
    if not dates.size or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("Calendar must contain increasing unique YYYYMMDD dates")
    return dates


def valuation_values(market_value, denominator):
    values = ratio(market_value, denominator).to_numpy(dtype=np.float64)
    return np.round(values, decimals=4)


def financial_denominators(path, stock, index, value_field, *, calendar, market_value=None):
    periods = {"Q1": 3, "S1": 6, "CQ3": 9, "Q3": 9, "A": 12}
    income = value_field == "NIncomeAttrP"
    columns = (["PE_TTM", "PE", "annual_income", "preferred_annual", "historical_ttm",
                "current_period", "historical_period", "revised_ttm", "recovered_ttm"] if income else ["PB"])
    rows = pd.read_csv(path, dtype={"secID": str})
    if not rows["secID"].eq(stock).all():
        raise ValueError(f"{path}: unexpected secID")
    types = ["Q1", "S1", "CQ3" if income else "Q3", "A"]
    rows = rows.loc[pd.to_numeric(rows["mergedFlag"]).eq(1) & rows["reportType"].isin(types)].copy()
    rows["disclosed"] = pd.to_datetime(rows["actPubtime"], format="mixed", errors="coerce")
    rows["endDate"] = pd.to_datetime(rows["endDate"], format="%Y-%m-%d")
    if income and "endDateRep" in rows:
        rows["endDateRep"] = pd.to_datetime(rows["endDateRep"], format="mixed", errors="coerce")
    else:
        rows["endDateRep"] = pd.NaT
    rows = rows.dropna(subset=["disclosed", "endDate"])
    rows["disclosureDay"] = rows["disclosed"].dt.normalize()
    disclosed = rows["disclosureDay"].dt.strftime("%Y%m%d").astype("int64").to_numpy()
    # Do not infer closures outside the available calendar.
    covered = (disclosed >= calendar[0]) & (disclosed <= calendar[-1])
    effective = disclosed.copy()
    effective[covered] = calendar[np.searchsorted(calendar, disclosed[covered], side="right") - 1]
    rows["effectiveDate"] = effective
    rows["updateTime"] = pd.to_datetime(rows["updateTime"], errors="coerce")
    values = pd.to_numeric(rows[value_field], errors="coerce")
    rows["amount"] = values.where(rows["currencyCD"].eq("CNY") & np.isfinite(values))
    if not income:
        rows = rows.dropna(subset=["amount"])
    rows = rows.sort_values(["disclosed", "updateTime"], na_position="first", kind="stable")

    known = {}
    valid_income = {}
    valid_income_dates = {}
    valid_income_versions = {}
    comparative_income = {}
    active_annual_period = None
    last_ttm_period = None
    last_ttm = np.nan
    last_ttm_income = np.nan
    history = []
    publication_days = []
    for disclosed_day, reports in rows.groupby("effectiveDate", sort=False):
        for report in reports.itertuples(index=False):
            months = periods[report.reportType]
            known[report.endDate] = (report.amount, months)
            # TTM uses the latest valid value for each report period.
            if income and np.isfinite(report.amount):
                valid_income[report.endDate] = report.amount
                valid_income_dates[report.endDate] = report.disclosureDay
                version = report.disclosed
                valid_income_versions[report.endDate] = version
                if pd.notna(report.endDateRep) and report.endDateRep > report.endDate:
                    key = (report.endDate, report.endDateRep)
                    comparative_income[key] = (report.amount, version)
        latest = max(known)
        amount, months = known[latest]
        if income:
            ttm = valid_income.get(latest, np.nan)
            co_disclosed_period = None
            if months != 12:
                year_end = pd.Timestamp(latest.year - 1, 12, 31)
                previous = latest - pd.DateOffset(years=1)
                prior_annual = valid_income.get(year_end, np.nan)
                prior_same = valid_income.get(previous, np.nan)
                comparative = comparative_income.get((previous, latest))
                # Prefer the comparative when the disclosure timestamps are identical.
                if comparative is not None and comparative[1] >= valid_income_versions[previous]:
                    prior_same = comparative[0]
                ttm += prior_annual
                ttm -= prior_same
                if (months == 3 and previous not in valid_income and latest in valid_income
                        and np.isfinite(prior_annual) and prior_annual != 0
                        and valid_income_dates[latest] == valid_income_dates[year_end]):
                    co_disclosed_period = year_end
            annual = max((end for end, profit in valid_income.items()
                          if known[end][1] == 12 and profit != 0), default=None)
            if np.isfinite(ttm) and ttm != 0:
                active_annual_period = None
                last_ttm_period = latest
                last_ttm = ttm
                last_ttm_income = valid_income[latest]
            elif co_disclosed_period is not None:
                active_annual_period = co_disclosed_period
            preferred_annual = np.nan
            if active_annual_period is not None:
                # A repeat disclosure changes the date, not the active annual profit.
                if annual is not None and annual > active_annual_period:
                    active_annual_period = annual
                active_profit = valid_income[active_annual_period]
                if active_profit == 0:
                    active_annual_period = None
                else:
                    preferred_annual = active_profit
            # Pre-market TTM can take precedence over an older annual report.
            historical = last_ttm if last_ttm_period is not None and (annual is None or last_ttm_period > annual) else np.nan
            # Look for an earlier complete TTM before falling back to annual income.
            recovered = np.nan
            if not np.isfinite(ttm) and not np.isfinite(historical):
                for candidate in sorted(valid_income, reverse=True):
                    if candidate >= latest or (annual is not None and candidate <= annual):
                        continue
                    prior_year_end = pd.Timestamp(candidate.year - 1, 12, 31)
                    prior_period = candidate - pd.DateOffset(years=1)
                    prior_profit = valid_income.get(prior_period, np.nan)
                    comparative = comparative_income.get((prior_period, candidate))
                    if comparative is not None and comparative[1] >= valid_income_versions[prior_period]:
                        prior_profit = comparative[0]
                    candidate_ttm = valid_income[candidate] + valid_income.get(prior_year_end, np.nan) - prior_profit
                    if np.isfinite(candidate_ttm) and candidate_ttm != 0:
                        recovered = candidate_ttm
                        break
            revised = np.nan
            if not np.isfinite(ttm) and last_ttm_period is not None:
                comparative = comparative_income.get((last_ttm_period, latest))
                if (comparative is not None
                        and comparative[1] >= valid_income_versions[last_ttm_period]
                        and comparative[0] != last_ttm_income):
                    updated = last_ttm + (comparative[0] - last_ttm_income)
                    if np.isfinite(updated) and updated != 0:
                        revised = updated
            history.append((ttm, amount * 12 / months, valid_income.get(annual, np.nan),
                            preferred_annual, historical, latest.value,
                            last_ttm_period.value if last_ttm_period is not None else np.nan, revised, recovered))
        else:
            history.append((amount,))
        publication_days.append(disclosed_day)

    events = pd.DataFrame(history, index=pd.Index(publication_days, dtype="int64"),
                          columns=columns, dtype="float64")
    aligned = events.reindex(index, method="ffill")
    if income:
        annual = aligned.pop("annual_income")
        preferred_annual = aligned.pop("preferred_annual")
        historical = aligned.pop("historical_ttm")
        current_period = aligned.pop("current_period")
        historical_period = aligned.pop("historical_period")
        revised_ttm = aligned.pop("revised_ttm")
        recovered_ttm = aligned.pop("recovered_ttm")
        if market_value is not None:
            ttm = aligned["PE_TTM"]
            current = ttm.where(np.isfinite(ttm) & ttm.ne(0))
            market = market_value.reindex(index)
            traded = np.isfinite(market) & market.gt(0)
            # Carry only TTM that was computable on a trading day.
            previous = current.where(traded).ffill()
            previous_period = current_period.where(traded & current.notna()).ffill()
            # A comparative revision applies only to a fallback from the same report period.
            previous = previous.mask(previous_period.eq(historical_period) & revised_ttm.notna(), revised_ttm)
            historical = historical.mask(historical.notna() & revised_ttm.notna(), revised_ttm)
            # An explicitly zero TTM has no valuation, even when fallback data exists.
            fallback = (
                current.fillna(preferred_annual).fillna(previous).fillna(historical)
                .fillna(recovered_ttm).fillna(annual)
            )
            aligned["PE_TTM"] = fallback.mask(ttm.eq(0))
    return aligned


def market_values(close_text, shares):
    """Multiply source decimal prices by effective share counts before conversion."""
    result = np.full(shares.shape, np.nan, dtype=np.float64)
    for row, (price_text, counts) in enumerate(zip(close_text, shares.to_numpy())):
        if pd.isna(price_text) or np.isnan(counts).all():
            continue
        price = Decimal(str(price_text))
        if not price.is_finite() or price <= 0:
            continue
        for column, count in enumerate(counts):
            if np.isfinite(count):
                result[row, column] = float(price * Decimal(str(count)))
    return result


def derive(args):
    dates = read_trading_calendar(args.calendar)
    #读取指定日期的数据
    index = pd.Index(dates[(dates >= args.begin) & (dates <= args.end)], name="di")
    if not len(index):
        raise ValueError("The requested range has no calendar dates")
    #行情字段映射
    fields_n = {name + "N": vendor for name, vendor in PRICE.items()}
    fields_n.update(preCloseN="actPreClosePrice", returnReferenceN="preClosePrice",
                    turnoverValue="turnoverValue", dealAmount="dealAmount",
                    tradeStatus="isOpen")
    income_path = args.raw / "fdmt_is.csv"
    balance_path = args.raw / "fdmt_bs.csv"
    financial = income_path.is_file() or balance_path.is_file()
    if not financial:
        fields_n.update(PE_TTM="PE", PE="PE1", PB="PB")
    # 修改点：后复权开、高、低、收恢复为直接读取 adjusted.csv。
    fields_a = {name + "A": vendor for name, vendor in PRICE.items()}
    fields_a["accumAdjFactorA"] = "accumAdjFactor"

    #加载四类数据
    unadjusted = load(
        args.raw / "unadjusted.csv", args.stock, fields_n,
        price_text={"closePrice": "closeText", "preClosePrice": "returnReferenceText"},
    )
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
    # 修改点：已退市证券若两套行情同时停在明确未交易日，允许尾段缺行，保留 NaN。
    if args.delist_date <= args.end and not unadjusted.empty and not adjusted.empty:
        last_bar = unadjusted.index[-1]
        if (last_bar == adjusted.index[-1] and last_bar < args.delist_date
                and unadjusted.at[last_bar, "tradeStatus"] == 0):
            unexplained &= index <= last_bar
    if unexplained.any():
        raise ValueError(f"Missing unadjusted bar on {index[unexplained][0]}")
    traded = bars["tradeStatus"].eq(1)
    if (traded & ~index.isin(adjusted.index)).any():
        raise ValueError("Missing adjusted rows on actual trading dates")
    # 修改点：缺少原始交易状态时保留 NaN，区分缺失和明确的未交易（0）。
    has_trade_status = bars["tradeStatus"].notna()
    #合并所有数据：未复权行情+后复权行情+涨跌停价格+股票状态，辅助数据
    # 修改点：当天没有原始行情行时，即使限价接口返回数据也保留 NaN。
    frame = bars.join(adjusted.reindex(index)).join(limits.reindex(unadjusted.index).reindex(index)).join(status)
    # 修改点：退市日及以后不再标记 ST，退市前沿用逐日状态。
    frame.loc[index >= args.delist_date, "st"] = 0
    
    #处理复权因子
    # 修改点：每次按本次截止日的最新有效因子重新归一整段历史。
    factors = adjusted.loc[adjusted.index <= args.end, "accumAdjFactorA"].dropna()
    anchor = args.anchor_factor
    if anchor is None and not factors.empty:
        anchor = factors.iloc[-1]
    # 修改点：无交易和复权因子时，空行情或区间在上市期外均可保留 NaN。
    both_quotes_empty = unadjusted.empty and adjusted.empty
    if anchor is None and not traded.any() and factors.empty and (both_quotes_empty or not listed.any()):
        frame["accumAdjFactorB"] = np.nan
    else:
        if anchor is None or not np.isfinite(anchor) or anchor <= 0:
            raise ValueError("Provide a positive final adjustment factor")
        frame["accumAdjFactorB"] = frame["accumAdjFactorA"].astype("float32") / np.float32(anchor)
    
    apply_listing_references(frame, traded, args)

    #金融指标
    close_text = frame.pop("closeText")
    frame["ret1d"] = daily_return(close_text, frame.pop("returnReferenceText"))
    frame.pop("returnReferenceN")
    shares = effective_shares(args.raw / "equ_share.csv", args.stock, index)
    if shares.loc[listed, "sharesAll"].isna().any():
        raise ValueError("Missing effective share capital during the listing period")
    # 修改点：股本仅在上市期间的实际交易日输出，市值和换手沿用这一缺失值规则。
    frame[["sharesAll", "freeShares"]] = shares.where(
        listed & traded, axis=0
    )
    frame[["marketValue", "negMarketValue"]] = market_values(
        close_text, frame[["sharesAll", "freeShares"]],
    )
    if financial:
        income = financial_denominators(
            income_path, args.stock, index, "NIncomeAttrP", calendar=dates, market_value=frame["marketValue"]
        )
        equity = financial_denominators(balance_path, args.stock, index, "TEquityAttrP", calendar=dates)
        for field, denominator in income.join(equity).items():
            frame[field] = valuation_values(frame["marketValue"], denominator)
    free_shares = frame["freeShares"].where(frame["freeShares"].gt(0))
    # Match the stored volume precision before calculating turnover.
    volume_for_turn = frame["volumeN"].astype("float32").astype("float64")
    frame["turn"] = np.rint(ratio(volume_for_turn, free_shares) * 10000)
    frame["freeTurn"] = free_turn(frame["turnoverValue"], frame["negMarketValue"])
    #计算涨跌停
    upper, lower = frame["limitUpPriceN"], frame["limitDownPriceN"]
    close = frame["closeN"]
    hit = (traded & upper.gt(0) & lower.gt(0)
           & (close.sub(upper).abs().le(upper * 0.0001)
              | close.sub(lower).abs().le(lower * 0.0001)))
    # 缺少原始交易状态时，两个涨跌停标记也输出 NaN。
    frame["MaxAndDown"] = hit.astype(int).where(has_trade_status)
    one_type_hit = hit & frame["highN"].sub(frame["lowN"]).le(0.001)
    frame["oneTypeMaxAndDown"] = one_type_hit.astype(int).where(has_trade_status)
    #将上市满一年之后的日期标记为有效
    frame["valid"] = (index.isin(unadjusted.index) & (index > args.list_date + 10000)).astype(int)
    frame["ii"] = int(args.stock.split(".")[0])
    frame["di"] = index
    return frame


def build(args):
    write_daily(derive(args), args.output, args.stock)


def write_daily(frame, output_root, stock):
    output = output_root / stock
    if output.exists():
        raise FileExistsError(output)
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".daily-", dir=output_root) as temp:
        staged = Path(temp) / stock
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
    batch = commands.add_parser("fetch-batch", help="批量下载七类原始 CSV")
    batch.set_defaults(run=fetch_batch)
    batch.add_argument("--stocks", nargs="+", required=True)
    batch.add_argument("--batch-size", type=int, default=20)
    batch.add_argument("--begin", type=day, required=True)
    batch.add_argument("--end", type=day, required=True)
    batch.add_argument("--raw", type=Path, required=True, help="新建的批量原始 CSV 根目录")
    commands.choices["context"].add_argument("--calendar", type=Path, default=CALENDAR)
    offline = commands.choices["build"]
    offline.add_argument("--calendar", type=Path, default=CALENDAR)
    offline.add_argument("--output", type=Path, default=OUTPUT)
    offline.add_argument("--list-date", type=day, required=True)
    offline.add_argument("--delist-date", type=day, default=99991231)
    offline.add_argument("--anchor-factor", type=float,
                         help="原快照末个有效因子；省略则用输入后复权 CSV 的末个有效因子")
    args = parser.parse_args()
    stocks = args.stocks if args.command == "fetch-batch" else [args.stock]
    if any(not re.fullmatch(r"[0-9]{6}\.(XSHG|XSHE)", stock) for stock in stocks):
        parser.error("股票代码必须为沪深六位股票代码加交易所后缀")
    if args.command == "fetch-batch" and (args.batch_size < 1 or len(set(stocks)) != len(stocks)):
        parser.error("股票代码不能重复，--batch-size 必须为正整数")
    if args.begin > args.end:
        parser.error("--begin 必须早于或等于 --end")
    args.run(args)


if __name__ == "__main__":
    main()

