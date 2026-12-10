"""Build a single raw day panel from daily histories and stock-pool data."""

import argparse
from pathlib import Path
from os import link
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


RAW_FEATURES = {
    "high": "highA",
    "open": "openA",
    "low": "lowA",
    "close": "closeA",
    "vwap": "vwapA",
    "volume": "volumeA",
}
REQUIRED_FIELDS = ("di", "tradeStatus", *RAW_FEATURES.values())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build raw day features and an advanceWholeMarketNew mask."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Directory containing LX_STK_BASIC_DAILY and LX_STK_POOL_BASIC.",
    )
    parser.add_argument(
        "--start-date", type=int, help="Inclusive YYYYMMDD."
    )
    parser.add_argument(
        "--end-date", type=int, help="Inclusive YYYYMMDD."
    )
    parser.add_argument("--output", type=Path, required=True, help="New day-panel Parquet file.")
    parser.add_argument("--input-panel", type=Path, help="Add labels to an existing day-panel Parquet.")
    parser.add_argument("--target-start-offset", type=int, default=1)
    parser.add_argument("--target-end-offset", type=int, default=11)
    args = parser.parse_args()
    raw = (args.source_root, args.start_date, args.end_date)
    if args.input_panel is None and any(value is None for value in raw):
        parser.error("Supply --input-panel or all of --source-root, --start-date and --end-date.")
    if args.input_panel is not None and any(value is not None for value in raw):
        parser.error("--input-panel cannot be combined with raw-source options.")
    return args


def read_field(folder, field):
    path = folder / f"{field}.dat"
    if not path.is_file():
        raise FileNotFoundError(f"Missing required field: {path}")
    dtype = "<i4" if field == "di" else "<f4"
    return np.fromfile(path, dtype=dtype)


def read_stock(folder):
    """Read only fields needed by the current six-raw-feature definition."""
    values = {field: read_field(folder, field) for field in REQUIRED_FIELDS}
    length = len(values["di"])
    mismatched = [field for field, column in values.items() if len(column) != length]
    if mismatched:
        raise ValueError(
            f"{folder.name} has fields with lengths different from di.dat: {mismatched}"
        )
    return values


def validate_arguments(args):
    if args.start_date > args.end_date:
        raise ValueError("--start-date must not be after --end-date")
    if args.output.suffix.lower() != ".parquet":
        raise ValueError("--output must end in .parquet")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    daily_root = args.source_root / "LX_STK_BASIC_DAILY"
    pool_path = args.source_root / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet"
    if not daily_root.is_dir():
        raise FileNotFoundError(f"Daily-data directory not found: {daily_root}")
    if not pool_path.is_file():
        raise FileNotFoundError(f"Pool file not found: {pool_path}")
    return daily_root, pool_path


def build_raw_panel(args):
    build_started = perf_counter()
    daily_root, pool_path = validate_arguments(args)
    # The source parquet is the authoritative time-varying pool membership mask.
    print("Loading advanceWholeMarketNew pool mask...")
    pool_started = perf_counter()
    pool = pd.read_parquet(pool_path)
    pool.index = pd.Index(pool.index.astype("int64"), name="trade_date")
    pool = pool.loc[(pool.index >= args.start_date) & (pool.index <= args.end_date)]
    print(f"Pool mask loaded in {perf_counter() - pool_started:.1f}s.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stock_folders = sorted(folder for folder in daily_root.iterdir() if folder.is_dir())
    schema = pa.schema([
        ("date", pa.date32()),
        ("stock_id", pa.string()),
        *((name, pa.float32()) for name in RAW_FEATURES),
        ("in_pool", pa.bool_()),
    ])
    written_rows = 0
    pooled_rows = 0

    with NamedTemporaryFile(prefix="day-panel-", suffix=".tmp", dir=args.output.parent,
                            delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            with tqdm(stock_folders, desc="Reading stock histories", unit="stock") as progress:
                for folder in progress:
                    values = read_stock(folder)
                    selected = (
                        (values["di"] >= args.start_date)
                        & (values["di"] <= args.end_date)
                        & (values["tradeStatus"] == 1)
                    )
                    if selected.any():
                        dates = values["di"][selected]
                        # Stocks absent from the pool table, dates outside it, and non-1 values are out of pool.
                        if folder.name in pool.columns:
                            membership = pool[folder.name].reindex(dates, fill_value=0).eq(1).to_numpy()
                        else:
                            membership = np.zeros(len(dates), dtype=bool)

                        columns = [
                            pd.to_datetime(dates.astype(str), format="%Y%m%d").date,
                            [folder.name] * len(dates),
                            *(values[source][selected] for source in RAW_FEATURES.values()),
                            membership,
                        ]
                        writer.write_table(pa.Table.from_arrays(columns, schema=schema))

                        written_rows += len(dates)
                        pooled_rows += int(membership.sum())
                    progress.set_postfix(rows=f"{written_rows:,}", in_pool=f"{pooled_rows:,}")
        if not written_rows:
            raise ValueError("No normal-trading rows in the selected date range.")
        link(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"Wrote {written_rows:,} normal-trading rows to {args.output}")
    print(f"advanceWholeMarketNew member rows: {pooled_rows:,}")
    print(f"Dataset build completed in {perf_counter() - build_started:.1f}s.")


def write_labeled_panel(source_path, output, start_offset, end_offset):
    if not 0 < start_offset < end_offset:
        raise ValueError("Target offsets must satisfy 0 < start < end.")
    if output.suffix.lower() != ".parquet":
        raise ValueError("--output must end in .parquet")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="day-target-", suffix=".tmp", dir=output.parent,
                            delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with pq.ParquetFile(source_path) as source:
            calendar_days = set()
            for batch in source.iter_batches(columns=["date"]):
                calendar_days.update(np.unique(batch.column(0).cast(pa.int32()).to_numpy()).tolist())
            if not calendar_days:
                raise ValueError("The source day panel contains no observations.")
            calendar = np.asarray(sorted(calendar_days), dtype=np.int32)
            raw_schema = source.schema_arrow
            columns = [name for name in raw_schema.names if name != "target_return"]
            schema = pa.schema([*(raw_schema.field(name) for name in columns),
                                ("target_return", pa.float32())], metadata={
                **(raw_schema.metadata or {}),
                b"target_start_offset": str(start_offset).encode(),
                b"target_end_offset": str(end_offset).encode(),
            })
            seen = set()
            with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
                for index in tqdm(range(source.num_row_groups), desc="Computing return labels", unit="stock"):
                    table = source.read_row_group(index, columns=columns)
                    stocks = table["stock_id"].unique().to_pylist()
                    if len(stocks) != 1 or stocks[0] is None or stocks[0] in seen:
                        raise ValueError("Expected one row group per stock from the day-panel builder.")
                    seen.add(stocks[0])
                    days = table["date"].cast(pa.int32()).to_numpy()
                    positions = np.searchsorted(calendar, days)
                    if len(np.unique(positions)) != len(positions):
                        raise ValueError(f"Duplicate observation dates for {stocks[0]}.")
                    close = np.full(len(calendar), np.nan, dtype=np.float32)
                    close[positions] = table["close"].to_numpy()
                    target = np.full(len(positions), np.nan, dtype=np.float32)
                    covered = positions < len(calendar) - end_offset
                    start = close[positions[covered] + start_offset]
                    end = close[positions[covered] + end_offset]
                    valid = (start > 0) & (end > 0)
                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                        target[np.flatnonzero(covered)[valid]] = end[valid] / start[valid] - 1
                    values = pa.array(target, mask=~np.isfinite(target), type=pa.float32())
                    writer.write_table(pa.Table.from_arrays([*(table[name] for name in columns), values],
                                                           schema=schema))
        link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote labeled day panel to {output}.")


def build_dataset(args):
    if not 0 < args.target_start_offset < args.target_end_offset:
        raise ValueError("Target offsets must satisfy 0 < start < end.")
    if args.output.suffix.lower() != ".parquet" or args.output.exists():
        raise ValueError("--output must name a new .parquet file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="raw-day-panel-", dir=args.output.parent) as directory:
        raw = Path(directory) / "raw.parquet"
        build_raw_panel(argparse.Namespace(**{**vars(args), "output": raw}))
        write_labeled_panel(raw, args.output, args.target_start_offset, args.target_end_offset)


def main():
    args = parse_args()
    if args.input_panel is not None:
        write_labeled_panel(args.input_panel, args.output, args.target_start_offset, args.target_end_offset)
    else:
        build_dataset(args)


if __name__ == "__main__":
    main()
