"""Compare a downloaded industry record with the local daily industry table."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", default="000001.XSHE")
    parser.add_argument("--date", default="2026-07-01", help="YYYY-MM-DD")
    args = parser.parse_args()
    ticker, exchange = args.stock.split(".")
    target_day = pd.Timestamp(args.date)

    root = Path(__file__).resolve().parent
    downloaded = pd.read_csv(root / "output" / "equ_industry.csv", dtype=str)
    start = pd.to_datetime(downloaded["intoDate"])
    end = pd.to_datetime(downloaded["outDate"])
    # Treat outDate as exclusive for this comparison.
    active = downloaded.loc[
        downloaded["ticker"].eq(ticker)
        & downloaded["exchangeCD"].eq(exchange)
        & start.le(target_day)
        & (end.isna() | end.gt(target_day))
    ]
    fields = [
        "intoDate", "outDate", "industryID1", "industryName1",
        "industryID2", "industryName2", "industryID3", "industryName3",
    ]
    print(f"{args.stock} {target_day.date()} CSV 有效记录（{len(active)} 条）")
    print(active[fields].to_string(index=False), flush=True)

    industry_dir = root / "LX_STK_INFO_INDUSTRY"
    local = pd.read_parquet(
        industry_dir / "申万行业分类(2021)_股票行业分类.parquet",
        columns=["date", args.stock],
    )
    # Pandas can restore the Parquet date field as a named index.
    if "date" in local.columns:
        date_values = local["date"]
    elif "date" in local.index.names:
        date_values = local.index.get_level_values("date")
    else:
        raise ValueError("Local industry table has no 'date' column or index level.")
    dates = pd.to_datetime(date_values.astype(str))
    values = local.loc[dates == target_day, args.stock]
    print("\n本地 Parquet 当日值", values.tolist(), flush=True)

    mapping = pd.read_parquet(
        industry_dir / "申万行业分类(2021)_行业代码名称映射.parquet",
        columns=["industryID", "indexSymbol", "industryName"],
    )
    codes = set(values.dropna().astype(str))
    matched = mapping.loc[
        mapping["industryID"].astype(str).isin(codes)
        | mapping["indexSymbol"].astype(str).isin(codes)
    ]
    print("\n本地行业代码名称映射")
    print(matched.to_string(index=False))


if __name__ == "__main__":
    main()
