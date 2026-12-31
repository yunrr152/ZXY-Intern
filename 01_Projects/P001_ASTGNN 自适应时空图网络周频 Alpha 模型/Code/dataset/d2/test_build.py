"""Small synthetic regression. Run from Code with python -m unittest dataset.d2.test_build."""

from collections import Counter
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from dataset.build_day_dataset import RAW_FEATURES, export_daily_samples
from training.daily_samples import PreparedSampleYear, open_daily_samples, read_sample
from .build import build_dataset
from .config import DatasetConfig, FrozenConfig, RollingConfig
from .feature_engine import DayFeatureEngine
from .preprocessing import relative_window
from .splits import attach_active_stocks, make_splits


def synthetic_panel(path):
    days = [date(y, m, d) for y in range(2006, 2020) for m in range(1, 13) for d in (1, 15)]
    rows = []
    for stock in reversed(range(6)):
        for i, day in enumerate(days):
            if stock == 1 and i in (61, 62, 120, 121, 122):
                continue
            close = 20 + stock + (i % 19) * (stock + 1) / 17
            values = [close + 1, close - .2, close - 1, close, close + .1, 100]
            if stock == 2 and i == 72:
                values[0] = None
            if stock == 3 and i == 73:
                values[-1] = 0
            if stock == 4 and i == 74:
                values[0] = 10000
                values[-1] = 200  # Sparse variation with zero MAD.
            rows.append(dict(date=day, stock_id=str(stock), in_pool=stock != 5 or i % 3 == 0,
                             target_return=None if i % 17 == 0 else (stock - i) / 1000,
                             **dict(zip(RAW_FEATURES, values))))
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"target_start_offset": b"1", b"target_end_offset": b"11"})
    pq.write_table(table, path)


def reference_stats(raw, dates, config):
    # Only the tiny test fixture is concatenated. D2 rounds before fitting.
    dtype = np.float32 if isinstance(config, RollingConfig) else np.float64
    windows = [relative_window(raw[d][1], config)[1].astype(dtype) for d in dates]
    x = np.concatenate(windows).reshape(-1, 6).astype(np.float64)
    median = np.median(x, axis=0)
    mad = np.median(np.abs(x - median), axis=0)
    width = np.where(mad > 1e-12, config.mad_n * mad, np.inf)
    clipped = np.clip(x, median - width, median + width)
    mean, std = clipped.mean(axis=0), clipped.std(axis=0)
    if isinstance(config, RollingConfig):
        limit = float(np.finfo(np.float32).max)
        return [np.maximum(median - width, -limit), np.minimum(median + width, limit),
                mean, np.where(std > 0, std, 1.)]
    return dict(median=median, mad=mad, mean=mean, std=std, observations=len(x))


class BuildTest(unittest.TestCase):
    def test_daily_builds(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            panel = root / "panel.parquet"
            synthetic_panel(panel)
            args = SimpleNamespace(seq_len=30, target_start_offset=1, target_end_offset=11,
                                   sample_start_date=None, sample_end_date=None)
            export_daily_samples(panel, root, args)
            dates = json.loads((root / "manifest.json").read_text())["calendar"]
            raw = {d: read_sample(root / "samples" / f"{d}.parquet", 30, True) for d in dates}
            with patch("training.rolling.MARKET_CALENDAR", root / "absent"), patch("utils.logger.LOG_ROOT", root / "logs"):
                for cls in (RollingConfig, FrozenConfig, DatasetConfig):
                    with self.subTest(version=cls.dataset_prefix):
                        self.check_version(panel, dates, raw, cls(last_prediction_year=2019))

    def check_version(self, panel, dates, raw, config):
        output = panel.parent / config.dataset_prefix / "P1"
        writes = Counter()
        original = pq.write_table

        def write(table, path, **kwargs):
            writes[path.name] += 1
            return original(table, path, **kwargs)

        with patch.object(pq, "write_table", write), patch.object(pq, "ParquetFile", wraps=pq.ParquetFile) as reads:
            build_dataset(panel, output, config)
            self.assertEqual(reads.call_count, 1)  # input panel only
        self.assertEqual(writes, Counter(f"{d}.parquet" for d in dates))
        with self.assertRaises(FileExistsError):
            build_dataset(panel, output, config)
        plan = make_splits(dates, config)
        path = output / "splits/rolling_2018_2019.json"
        actual = json.loads(path.read_text())
        stats = None
        if isinstance(config, FrozenConfig):
            fit = [d for d in dates if config.fit_start <= d <= config.fit_end][29:]
            stats = reference_stats(raw, fit, config)
            with np.load(output / config.stats_file) as saved:
                for k, v in stats.items():
                    np.testing.assert_allclose(saved[k], v, atol=1e-12, rtol=1e-12)
        engine = DayFeatureEngine(config, stats)
        stocks = {}
        for d in dates:
            ids, x, y = read_sample(output / "samples" / f"{d}.parquet", 30, True)
            stocks[d], expected, labels = engine.compute_day(*raw[d])
            self.assertEqual(ids, stocks[d])
            np.testing.assert_allclose(x, expected, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(y, labels)
        attach_active_stocks(plan, stocks)
        rolling = isinstance(config, RollingConfig)
        actual.pop("manifest_sha256")
        for year, entry in plan["years"].items():
            if rolling:
                expected = reference_stats(raw, entry["fit_dates"][29:], config)
                fitted = actual["years"][year].pop("statistics")
                np.testing.assert_allclose(fitted, expected, atol=1e-12, rtol=1e-12)
                self.assertEqual(fitted[1][-1], float(np.finfo(np.float32).max))
                self.assertGreater(fitted[3][-1], 0)
                self.assertLess(fitted[3][-1], 1)
        self.assertEqual(actual, plan)
        settings = SimpleNamespace(**vars(config), window_fill="forward", winsorize_mad_multiplier=config.mad_n,
                                   window_normalization="rolling_standardized" if rolling else "fully_preprocessed")
        reader = open_daily_samples(output, path, settings)
        reader.fingerprints(reader.years)
        for year in reader.years:
            split = reader.split(year, 1, settings)
            if rolling:
                day = reader.day_index[20090201]
                ids, raw_x, _ = reader._read(day, True)
                self.assertTrue((raw_x[:, :, -1] != 1).any())
                _, _, mean, std = reader.years[year]["statistics"]
                actual_volume = split["preprocessor"].transform(raw_x)[:, :, -1].numpy()
                np.testing.assert_allclose(actual_volume, (raw_x[:, :, -1].double().numpy() - mean[-1]) / std[-1],
                                           atol=1e-6, rtol=1e-6)
            prepared = PreparedSampleYear(reader, split["preprocessor"], torch.arange(6), settings,
                                          split["prediction_dates"])
            for phase in ("train_dates", "prediction_dates"):
                day = split[phase][-1]
                ids = prepared.pool_rows(day)
                x = prepared.window(day, ids)
                self.assertTrue(len(ids) and torch.isfinite(x).all())
                self.assertEqual(tuple(x.shape), (len(ids), 30, 6))

