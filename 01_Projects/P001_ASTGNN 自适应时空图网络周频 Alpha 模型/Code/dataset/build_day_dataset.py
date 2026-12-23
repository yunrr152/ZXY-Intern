"""Build labeled day panels, daily sample files, and offline rolling splits."""

import argparse
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta
import json
import re
from pathlib import Path
from os import link
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from utils.logger import dataset_identity, dataset_log_path, report, run_log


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
    parser.add_argument("--output", type=Path, help="New day-panel Parquet file.")
    parser.add_argument("--input-panel", type=Path, help="Existing day panel to label or export.")
    parser.add_argument("--log-file", type=Path, help="Override the dated log under logs/dataset.")
    parser.add_argument("--target-start-offset", type=int, default=1)
    parser.add_argument("--target-end-offset", type=int, default=11)
    parser.add_argument("--dataset-dir", type=Path, help="New directory for a daily dataset period.")
    parser.add_argument("--existing-dataset", type=Path, help="Prepare a new split plan for an existing period.")
    parser.add_argument("--sample-start-date", type=int, help="First decision date to export, YYYYMMDD.")
    parser.add_argument("--sample-end-date", type=int, help="Last decision date to export, YYYYMMDD.")
    parser.add_argument("--first-prediction-year", type=int)
    parser.add_argument("--last-prediction-year", type=int)
    parser.add_argument("--split-name", help="Name of the offline split plan without its .json suffix.")
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--training-years", type=int, default=10)
    parser.add_argument("--min-window-coverage", type=float, default=0.8)
    parser.add_argument("--window-normalization", choices=("standardized", "relative_to_end"), default="standardized")
    parser.add_argument("--winsorize-mad-multiplier", type=float, default=7.0)
    args = parser.parse_args()
    modes = (args.output, args.dataset_dir, args.existing_dataset)
    if sum(value is not None for value in modes) != 1:
        parser.error("Choose exactly one of --output, --dataset-dir or --existing-dataset.")
    raw = (args.source_root, args.start_date, args.end_date)
    if args.existing_dataset is not None:
        if args.input_panel is not None or any(value is not None for value in raw):
            parser.error("--existing-dataset cannot be combined with an input panel or raw sources.")
    elif args.input_panel is None and any(value is None for value in raw):
        parser.error("Supply --input-panel or all of --source-root, --start-date and --end-date.")
    elif args.input_panel is not None and any(value is not None for value in raw):
        parser.error("--input-panel cannot be combined with raw-source options.")

    years = (args.first_prediction_year, args.last_prediction_year)
    if any(year is not None for year in years) and (
        any(year is None for year in years) or not 1 <= years[0] <= years[1] < 9999
    ):
        parser.error("Supply both prediction years in ascending order.")
    if args.existing_dataset is not None and years[0] is None:
        parser.error("--existing-dataset requires both prediction years.")
    if years[0] is not None and args.output is not None:
        parser.error("Rolling splits require --dataset-dir or --existing-dataset.")
    if args.split_name and (years[0] is None or not re.fullmatch(r"[A-Za-z0-9_-]+", args.split_name)):
        parser.error("--split-name requires prediction years and only letters, digits, hyphens or underscores.")
    if not (args.seq_len > 0 and args.training_years > 0 and 0 <= args.min_window_coverage <= 1
            and np.isfinite(args.winsorize_mad_multiplier) and args.winsorize_mad_multiplier >= 0):
        parser.error("Invalid window, training length, coverage, or MAD multiplier.")
    if not 0 < args.target_start_offset < args.target_end_offset:
        parser.error("Target offsets must satisfy 0 < start < end.")
    sample_dates = (args.sample_start_date, args.sample_end_date)
    if any(value is not None for value in sample_dates) and args.dataset_dir is None:
        parser.error("Sample date bounds require --dataset-dir.")
    for bound in (args.start_date, args.end_date, *sample_dates):
        if bound is not None:
            try:
                if len(str(bound)) != 8:
                    raise ValueError(bound)
                datetime.strptime(str(bound), "%Y%m%d")
            except ValueError:
                parser.error(f"Invalid YYYYMMDD date: {bound}.")
    if all(value is not None for value in sample_dates) and sample_dates[0] > sample_dates[1]:
        parser.error("--sample-start-date must not be after --sample-end-date.")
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


def build_raw_panel(args, logger=None):
    build_started = perf_counter()
    daily_root, pool_path = validate_arguments(args)
    # The source parquet is the authoritative time-varying pool membership mask.
    report("Loading advanceWholeMarketNew pool mask...", logger)
    pool_started = perf_counter()
    pool = pd.read_parquet(pool_path)
    pool.index = pd.Index(pool.index.astype("int64"), name="trade_date")
    pool = pool.loc[(pool.index >= args.start_date) & (pool.index <= args.end_date)]
    report(f"Pool mask loaded in {perf_counter() - pool_started:.1f}s.", logger)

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

    report(f"Wrote {written_rows:,} normal-trading rows to {args.output}; "
           f"advanceWholeMarketNew member rows={pooled_rows:,}; "
           f"elapsed={perf_counter() - build_started:.1f}s.", logger)


def write_labeled_panel(source_path, output, start_offset, end_offset, logger=None):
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
                    valid = np.isfinite(start) & np.isfinite(end) & (start > 0) & (end > 0)
                    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                        target[np.flatnonzero(covered)[valid]] = end[valid] / start[valid] - 1
                    values = pa.array(target, mask=~np.isfinite(target), type=pa.float32())
                    writer.write_table(pa.Table.from_arrays([*(table[name] for name in columns), values],
                                                           schema=schema))
        link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    report(f"Wrote labeled day panel to {output}.", logger)


def build_dataset(args, logger=None):
    if not 0 < args.target_start_offset < args.target_end_offset:
        raise ValueError("Target offsets must satisfy 0 < start < end.")
    if args.output.suffix.lower() != ".parquet" or args.output.exists():
        raise ValueError("--output must name a new .parquet file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="raw-day-panel-", dir=args.output.parent) as directory:
        raw = Path(directory) / "raw.parquet"
        build_raw_panel(argparse.Namespace(**{**vars(args), "output": raw}), logger)
        write_labeled_panel(raw, args.output, args.target_start_offset, args.target_end_offset, logger)


def date_key(day):
    return day.year * 10000 + day.month * 100 + day.day


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export_daily_samples(panel_path, destination, args, logger=None):
    """Read the stock-oriented panel twice and write windows in decision-date order."""
    from training.daily_samples import file_digest, sample_schema

    epoch = date(1970, 1, 1)
    with panel_path.open("rb") as stream:
        source = pq.ParquetFile(stream)
        input_rows = source.metadata.num_rows
        columns = ["date", "stock_id", *RAW_FEATURES, "in_pool", "target_return"]
        if missing := set(columns).difference(source.schema_arrow.names):
            raise ValueError(f"Daily export requires a labeled panel. Missing {sorted(missing)}.")
        metadata = source.schema_arrow.metadata or {}
        offsets = [args.target_start_offset, args.target_end_offset]
        try:
            panel_offsets = [int(metadata[f"target_{side}_offset".encode()]) for side in ("start", "end")]
        except (KeyError, ValueError) as error:
            raise ValueError("The day panel has no valid target offset metadata.") from error
        if panel_offsets != offsets:
            raise ValueError(f"Panel target offsets {panel_offsets} differ from requested offsets {offsets}.")
        days, stocks = set(), set()
        for batch in source.iter_batches(columns=["date", "stock_id"]):
            if batch.column(0).null_count or batch.column(1).null_count:
                raise ValueError("Day panel contains a missing date or stock identifier.")
            days.update(np.unique(batch.column(0).cast(pa.int32()).to_numpy()).tolist())
            stocks.update(batch.column(1).unique().to_pylist())
        if not days or "" in stocks:
            raise ValueError("The day panel has no data or contains an empty stock identifier.")
        days = np.asarray(sorted(days), dtype=np.int32)
        stocks = sorted(stocks)
        stock_index = {stock: index for index, stock in enumerate(stocks)}
        shape = (len(days), len(stocks))
        prices = np.full((*shape, len(RAW_FEATURES)), np.nan, dtype=np.float32)
        targets = np.full(shape, np.nan, dtype=np.float32)
        observed = np.zeros(shape, dtype=bool)
        in_pool = np.zeros(shape, dtype=bool)
        for batch in tqdm(source.iter_batches(columns=columns), desc="Indexing labeled observations", unit="batch"):
            fields = {name: batch.column(index) for index, name in enumerate(columns)}
            dates = fields["date"].cast(pa.int32()).to_numpy()
            day_rows = np.searchsorted(days, dates)
            stock_rows = np.fromiter(
                (stock_index[stock] for stock in fields["stock_id"].to_pylist()), dtype=np.intp, count=len(batch),
            )
            keys = day_rows * len(stocks) + stock_rows
            if observed[day_rows, stock_rows].any() or np.unique(keys).size != len(keys):
                raise ValueError("Duplicate (date, stock_id) in the day panel.")
            if fields["in_pool"].null_count:
                raise ValueError("Day panel contains a missing in_pool flag.")
            observed[day_rows, stock_rows] = True
            in_pool[day_rows, stock_rows] = fields["in_pool"].to_numpy(zero_copy_only=False)
            targets[day_rows, stock_rows] = fields["target_return"].to_numpy(zero_copy_only=False)
            for column, name in enumerate(RAW_FEATURES):
                prices[day_rows, stock_rows, column] = fields[name].to_numpy(zero_copy_only=False)
    calendar = [date_key(epoch + timedelta(days=int(day))) for day in days]
    start = args.sample_start_date or calendar[0]
    end = args.sample_end_date or calendar[-1]
    first, stop = bisect_left(calendar, start), bisect_right(calendar, end)
    if first >= stop:
        raise ValueError("The requested sample interval contains no trading days.")
    rows_in_range = int(observed[first:stop].sum())
    del observed
    samples = destination / "samples"
    samples.mkdir()
    schema = sample_schema(args.seq_len)
    files = {}
    for day in tqdm(range(first, stop), desc="Writing daily samples", unit="day"):
        rows = np.flatnonzero(in_pool[day])
        length = min(args.seq_len, day + 1)
        window = np.full((len(rows), args.seq_len, len(RAW_FEATURES)), np.nan, dtype=np.float32)
        window[:, -length:, :] = prices[day + 1 - length:day + 1, rows, :].transpose(1, 0, 2)
        values = pa.array(window.ravel(), type=pa.float32())
        labels = targets[day, rows]
        table = pa.Table.from_arrays([
            pa.array([stocks[row] for row in rows], type=pa.string()),
            pa.FixedSizeListArray.from_arrays(values, args.seq_len * len(RAW_FEATURES)),
            pa.array(labels, mask=~np.isfinite(labels), type=pa.float32()),
        ], schema=schema)
        key = calendar[day]
        path = samples / f"{key}.parquet"
        pq.write_table(table, path, compression="zstd")
        files[str(key)] = {"rows": len(rows), "sha256": file_digest(path)}
    write_json(destination / "manifest.json", {
        "version": 1,
        "calendar": calendar,
        "stocks": stocks,
        "features": list(RAW_FEATURES),
        "source_fields": list(RAW_FEATURES.values()),
        "seq_len": args.seq_len,
        "target_offsets": offsets,
        "source_panel_sha256": file_digest(panel_path),
        "samples": files,
    })
    if logger is not None:
        saved = sum(info["rows"] for info in files.values())
        logger.info("Prepared decision dates %d–%d, days=%d, panel_rows=%d, "
                    "rows_in_export_range=%d, outside_date_range=%d, outside_pool=%d, saved=%d",
                    calendar[first], calendar[stop - 1], len(files), input_rows, rows_in_range,
                    input_rows - rows_in_range, rows_in_range - saved, saved)


def rolling_dates(calendar, year, training_years, seq_len, end_offset):
    first_year = year - training_years - 1
    if first_year < calendar[0] // 10000:
        raise ValueError(f"Insufficient history for prediction year {year}.")
    start, stop, prediction, end = (bisect_left(calendar, boundary * 10000 + 101)
                                    for boundary in (first_year, year - 1, year, year + 1))
    fit_dates = calendar[start:stop]
    train_dates = calendar[max(start, seq_len - 1):max(0, stop - end_offset)]
    validation_dates = calendar[stop:max(0, prediction - end_offset)]
    prediction_dates = calendar[prediction:end]
    if not train_dates or not validation_dates or not prediction_dates:
        raise ValueError(f"Incomplete training, validation or prediction dates for {year}.")
    return {
        "fit_dates": fit_dates,
        "train_dates": train_dates,
        "validation_dates": validation_dates,
        "prediction_dates": prediction_dates,
        "factor_start": {str(lookback): bisect_left(train_dates, (year - 1 - lookback) * 10000 + 101)
                         for lookback in range(1, training_years + 1)},
    }


def build_rolling_splits(directory, args, logger=None):
    """Persist actual trading dates, eligible row offsets, and training-only statistics."""
    import torch

    from dataset.preprocessing import FeaturePreprocessor
    from training.daily_samples import PREPARATION_SETTINGS, file_digest, read_sample

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_digest = file_digest(manifest_path)
    if manifest.get("version") != 1 or manifest["features"] != list(RAW_FEATURES):
        raise ValueError("Unsupported daily dataset manifest or feature order.")
    seq_len = manifest["seq_len"]
    calendar = manifest["calendar"]
    years = {str(year): rolling_dates(calendar, year, args.training_years, seq_len, manifest["target_offsets"][1])
             for year in range(args.first_prediction_year, args.last_prediction_year + 1)}
    plan_days = set()
    fit_days = set()
    for entry in years.values():
        fit_days.update(entry["fit_dates"])
        for key in ("train_dates", "validation_dates", "prediction_dates"):
            plan_days.update(entry[key])
    missing = sorted(day for day in plan_days | fit_days if str(day) not in manifest["samples"])
    if missing:
        raise ValueError(f"{len(missing)} required sample files are outside the export; first missing date {missing[0]}.")
    split_dir = directory / "splits"
    split_dir.mkdir(exist_ok=True)
    name = args.split_name or f"rolling_{args.first_prediction_year}_{args.last_prediction_year}"
    plan_path = split_dir / f"{name}.json"
    if plan_path.exists():
        raise FileExistsError(f"Split plan already exists: {plan_path}. Choose a new --split-name.")
    stock_index = {stock: index for index, stock in enumerate(manifest["stocks"])}
    fit_features, fit_stocks = {}, {}
    rows = []
    window_excluded = scale_excluded = 0
    split_days = sorted(plan_days)
    relative_to_end = args.window_normalization == "relative_to_end"
    denominators = [list(RAW_FEATURES).index(name) for name in ("close", "volume")]
    for day in tqdm(sorted(plan_days | fit_days), desc="Preparing rolling inputs", unit="day"):
        path = directory / "samples" / f"{day}.parquet"
        if file_digest(path) != manifest["samples"][str(day)]["sha256"]:
            raise ValueError(f"Prepared sample has changed: {path}")
        stocks, window, _ = read_sample(path, seq_len)
        if day in fit_days and stocks:
            fit_stocks[day] = np.fromiter((stock_index[stock] for stock in stocks), dtype=np.int32)
            if not relative_to_end:
                fit_features[day] = torch.from_numpy(window[:, -1, :].copy())
        if day in plan_days:
            complete = np.isfinite(window).all(axis=2)
            eligible = complete[:, 0] & (complete.sum(axis=1) / seq_len >= args.min_window_coverage)
            covered = int(eligible.sum())
            window_excluded += len(stocks) - covered
            if relative_to_end:
                scale = window[:, -1, denominators]
                eligible &= (np.isfinite(scale) & (scale > 0)).all(axis=1)
                scale_excluded += covered - int(eligible.sum())
            rows.append(np.flatnonzero(eligible).astype(np.int32))

    for year, entry in years.items():
        days = [day for day in entry["fit_dates"] if day in fit_stocks]
        if not days:
            raise ValueError(f"No in-pool training observations for prediction year {year}.")
        active_ids = np.unique(np.concatenate([fit_stocks[day] for day in days]))
        entry["active_stocks"] = [manifest["stocks"][index] for index in active_ids]
        entry["statistics"] = None
        if not relative_to_end:
            stats = FeaturePreprocessor(args.winsorize_mad_multiplier).fit(
                torch.cat([fit_features[day] for day in days])
            )._statistics
            entry["statistics"] = [[value if np.isfinite(value) else None for value in tensor.tolist()]
                                   for tensor in stats]

    if logger is not None:
        for year, entry in years.items():
            for phase in ("train_dates", "validation_dates", "prediction_dates"):
                dates = entry[phase]
                logger.info("Prediction year %s, %s %d–%d, days=%d",
                            year, phase, dates[0], dates[-1], len(dates))
        if window_excluded or scale_excluded:
            logger.warning("Excluded from the split index: incomplete first day or insufficient "
                           "window coverage=%d, invalid end-of-window scale=%d. Samples remain on disk.",
                           window_excluded, scale_excluded)
        logger.info("Split index: dates=%d, eligible_rows=%d, minimum_coverage=%g, normalization=%s",
                    len(split_days), sum(map(len, rows)), args.min_window_coverage, args.window_normalization)

    offsets = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int32)
    row_table = pa.table({
        "date": pa.array(split_days, type=pa.int32()),
        "rows": pa.ListArray.from_arrays(pa.array(offsets), pa.array(np.concatenate(rows))),
    })
    with NamedTemporaryFile(dir=split_dir, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        pq.write_table(row_table, temporary, compression="zstd")
        rows_digest = file_digest(temporary)
        rows_name = f"rows-{rows_digest}.parquet"
        try:
            link(temporary, split_dir / rows_name)
        except FileExistsError:
            if file_digest(split_dir / rows_name) != rows_digest:
                raise ValueError("Existing stock row index has changed.")
    finally:
        temporary.unlink(missing_ok=True)
    write_json(plan_path, {
        "version": 1,
        "manifest_sha256": manifest_digest,
        "settings": {key: getattr(args, key) for key in PREPARATION_SETTINGS},
        "rows_file": rows_name,
        "rows_sha256": rows_digest,
        "years": years,
    })
    return plan_path


def build_daily_dataset(args, logger=None):
    destination = args.dataset_dir
    replace_empty = destination.is_dir() and not destination.is_symlink() and not any(destination.iterdir())
    if destination.is_symlink() or (destination.exists() and not replace_empty):
        raise FileExistsError(f"Dataset period is not empty: {destination}. Use --existing-dataset for splits.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="daily-samples-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "period"
        stage.mkdir()
        panel_path = args.input_panel
        if panel_path is None:
            panel_path = stage / "day_panel.parquet"
            build_dataset(argparse.Namespace(**{**vars(args), "output": panel_path}), logger)
        export_daily_samples(panel_path, stage, args, logger)
        split = None
        if args.first_prediction_year is not None:
            split = build_rolling_splits(stage, args, logger).relative_to(stage)
        if replace_empty:
            # Publish only after the full build; rmdir refuses a directory that gained files.
            destination.rmdir()
        stage.rename(destination)
    report(f"Published daily dataset to {destination}, manifest={destination / 'manifest.json'}.", logger)
    if split is not None:
        report(f"Published split plan to {destination / split}.", logger)


def main():
    args = parse_args()
    destination = args.existing_dataset or args.dataset_dir or args.output
    prefix, period = dataset_identity(destination)
    log_path = args.log_file or dataset_log_path(destination)
    with run_log(log_path, "dataset", f"destination={destination}") as logger:
        logger.info("Dataset=%s, period=%s, input=%s, requested_source_dates=%s–%s, "
                    "requested_decision_dates=%s–%s, window=%s, label_offsets=%s/%s",
                    prefix, period, args.existing_dataset or args.input_panel or args.source_root,
                    args.start_date, args.end_date, args.sample_start_date, args.sample_end_date,
                    args.seq_len if args.existing_dataset is None else None,
                    args.target_start_offset if args.existing_dataset is None else None,
                    args.target_end_offset if args.existing_dataset is None else None)
        if args.existing_dataset is not None:
            report(f"Published split plan to {build_rolling_splits(args.existing_dataset, args, logger)}.", logger)
        elif args.dataset_dir is not None:
            build_daily_dataset(args, logger)
        elif args.input_panel is not None:
            write_labeled_panel(args.input_panel, args.output, args.target_start_offset, args.target_end_offset, logger)
        else:
            build_dataset(args, logger)


if __name__ == "__main__":
    main()
