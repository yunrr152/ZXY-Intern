"""D2、D3、D4 共享建库逻辑。通过 run.py build --dataset-config 选择版本。"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from dataset.build_day_dataset import index_daily_panel, write_json
from dataset.day import FEATURES
from training.daily_samples import file_digest, sample_schema
from utils.logger import dataset_log_path, report, run_log
from .config import DATASET_ROOT, DEFAULT_OUTPUT, DEFAULT_PANEL, DatasetConfig, FrozenConfig, RollingConfig
from .feature_engine import DayFeatureEngine
from .frozen_stats import WindowCache, fit_frozen_stats
from .splits import attach_active_stocks, make_splits


def write_sample(path, stocks, features, targets):
    width = features.shape[1] * features.shape[2]
    table = pa.Table.from_arrays([
        pa.array(stocks, type=pa.string()),
        pa.FixedSizeListArray.from_arrays(pa.array(features.ravel(), type=pa.float32()), width),
        pa.array(targets, mask=~np.isfinite(targets), type=pa.float32()),
    ], schema=sample_schema(features.shape[1]))
    pq.write_table(table, path, compression="zstd")


def _prepare_samples(panel_path, args, stage, config, logger):
    started = perf_counter()
    manifest, days, window_at, input_rows, _ = index_daily_panel(panel_path, args)
    logger.info("Indexed panel: rows=%d, days=%d, elapsed=%.2fs", input_rows, len(days), perf_counter() - started)
    manifest_path = stage / "manifest.json"
    (stage / "samples").mkdir()
    if manifest["features"] != list(FEATURES):
        raise ValueError("行情字段顺序与模型输入定义不匹配。")
    plan = make_splits(manifest["calendar"], config)
    stats = None
    if isinstance(config, FrozenConfig):
        started = perf_counter()
        stats = fit_frozen_stats(stage, manifest, config, window_at)
        logger.info("Fitted frozen statistics: period=%s–%s, elapsed=%.2fs",
                    config.fit_start, config.fit_end, perf_counter() - started)
    engine = DayFeatureEngine(config, stats)
    rolling = isinstance(config, RollingConfig)
    periods = {}
    if rolling:
        periods = {year: entry["fit_dates"][config.seq_len - 1:]
                   for year, entry in plan["years"].items()}
    fit_days = {day for period in periods.values() for day in period}
    stocks_by_date = {}
    generation = writing = caching = 0.0
    started = perf_counter()
    # The cache lives beside the staging directory and is never published.
    cache = WindowCache(stage.parent, np.float32) if rolling else None
    with cache.writer() if rolling else nullcontext() as append:
        for i in tqdm(days, desc=f"Building {config.dataset_prefix} features"):
            tick = perf_counter()
            day = manifest["calendar"][i]
            stocks, raw, targets = window_at(i)
            selected, features, labels = engine.compute_day(stocks, raw, targets)
            generation += perf_counter() - tick
            if day in fit_days:
                tick = perf_counter()
                append(day, features)
                caching += perf_counter() - tick
            tick = perf_counter()
            path = stage / "samples" / f"{day}.parquet"
            write_sample(path, selected, features, labels)
            stocks_by_date[day] = selected
            manifest["samples"][str(day)] = {
                "rows": len(selected),
                "dropped": len(stocks) - len(selected),
                "valid_labels": int(np.isfinite(labels).sum()),
                "sha256": file_digest(path),
            }
            writing += perf_counter() - tick
    del window_at
    logger.info("Window generation=%.3fs, fit cache=%.3fs (%d dates), final writes including SHA256=%.3fs",
                generation, caching, len(fit_days), writing)
    samples = manifest["samples"]
    logger.info("Prepared windows: days=%d, kept_rows=%d, dropped_rows=%d, valid_labels=%d, elapsed=%.2fs",
                len(samples), sum(day["rows"] for day in samples.values()),
                sum(day["dropped"] for day in samples.values()),
                sum(day["valid_labels"] for day in samples.values()), perf_counter() - started)
    attach_active_stocks(plan, stocks_by_date)
    del stocks_by_date
    for year, fit_days in periods.items():
        entry = plan["years"][year]
        started = perf_counter()
        annual_stats, count = cache.fit(fit_days, config)
        logger.info("Fitted rolling statistics: prediction_year=%s, decision_dates=%s–%s, "
                    "days=%d, observations_per_feature=%d, elapsed=%.2fs",
                    year, fit_days[0], fit_days[-1], len(fit_days), count, perf_counter() - started)
        median, mad = annual_stats["median"], annual_stats["mad"]
        width = config.mad_n * mad
        # Finite bounds covering every float32 sample disable clipping in the existing reader.
        clip = mad > 1e-12
        limit = float(np.finfo(np.float32).max)
        lower = np.where(clip, median - width, -limit)
        upper = np.where(clip, median + width, limit)
        std = annual_stats["std"]
        entry["statistics"] = [
            values.tolist() for values in
            (lower, upper, annual_stats["mean"], np.where(std > 0, std, 1.0))
        ]
        logger.info("MAD clipping skipped: prediction_year=%s, features=%s",
                    year, [name for name, enabled in zip(FEATURES, clip) if not enabled])
    preprocessing = {
        "window_normalization": "relative_to_end",
        "price_reference": "close_T",
        "volume_reference": "volume_T",
        "missing": "forward_complete_bar",
        "winsorize": "mad",
        "standardization": config.standardization,
        "label": "raw_target_return",
        "config": asdict(config),
    }
    if rolling:
        preprocessing["mad_clip_threshold"] = 1e-12
    if stats is not None:
        preprocessing["stats_file"] = config.stats_file
        preprocessing["stats_sha256"] = file_digest(stage / config.stats_file)
    write_json(stage / "preprocessing.json", preprocessing)
    manifest.update(
        version=2, dataset_prefix=config.dataset_prefix, period=stage.name,
        sample_x="relative_window" if rolling else "fully_preprocessed",
        preprocessing_sha256=file_digest(stage / "preprocessing.json"),
    )
    write_json(manifest_path, manifest)
    plan["manifest_sha256"] = file_digest(manifest_path)
    splits = stage / "splits"
    splits.mkdir()
    name = f"rolling_{config.first_prediction_year}_{config.last_prediction_year}.json"
    write_json(splits / name, plan)
    return Path("splits") / name


def build_dataset(panel_path: Path, output: Path, config: DatasetConfig):
    panel_path = panel_path.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to((DATASET_ROOT / "astgnn/D1").resolve()):
        raise ValueError("输出路径不能位于 D1 数据目录内。")
    if output.parent.name in {"D2", "D3", "D4"} and output.parent.name != config.dataset_prefix.split("/")[-1]:
        raise ValueError("输出路径与数据集版本不匹配。")
    if output.exists():
        raise FileExistsError(f"输出目录已存在，请指定新的数据目录：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        seq_len=config.seq_len,
        target_start_offset=config.target_start_offset,
        target_end_offset=config.target_end_offset,
        sample_start_date=None,
        sample_end_date=None,
    )
    log_path = dataset_log_path(output)
    with run_log(log_path, "dataset", f"destination={output}") as logger:
        logger.info("Input=%s, standardization=%s, prediction_years=%d–%d, window=%d, label_offsets=%d/%d",
                    panel_path, config.standardization, config.first_prediction_year,
                    config.last_prediction_year, config.seq_len, config.target_start_offset,
                    config.target_end_offset)
        with TemporaryDirectory(prefix=".astgnn-", dir=output.parent) as temporary:
            stage = Path(temporary) / output.name
            stage.mkdir()
            split = _prepare_samples(panel_path, args, stage, config, logger)
            stage.rename(output)
        report(f"Published daily dataset to {output}, manifest={output / 'manifest.json'}.", logger)
        report(f"Published split plan to {output / split}. Dataset log: {log_path}", logger)
    return output


def main():
    parser = argparse.ArgumentParser(description="构建已完成窗口归一化和截面标准化的 ASTGNN D4 样本")
    parser.add_argument("--input-panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--first-prediction-year", type=int, default=DatasetConfig.first_prediction_year)
    parser.add_argument("--last-prediction-year", type=int, default=DatasetConfig.last_prediction_year)
    args = parser.parse_args()
    config = DatasetConfig(
        first_prediction_year=args.first_prediction_year,
        last_prediction_year=args.last_prediction_year,
    )
    print(build_dataset(args.input_panel, args.dataset_dir, config))


if __name__ == "__main__":
    main()
