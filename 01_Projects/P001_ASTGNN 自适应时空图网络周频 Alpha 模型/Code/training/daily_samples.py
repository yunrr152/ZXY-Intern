"""Read prepared decision-day samples and their offline rolling splits."""

from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from dataset.day import FEATURES
from dataset.preprocessing import FeaturePreprocessor
from training.prepared_year import finish_window
from training.rolling import (
    LEGACY_OPENING_YEAR_SPLIT_VERSION, SPLIT_RULE, calendar_digest, trading_calendar, uses_opening_year_split,
)


PREPARATION_SETTINGS = (
    "training_years", "min_window_coverage", "window_normalization", "winsorize_mad_multiplier",
)
PREPARED_WINDOW_MODES = {"fully_preprocessed", "rolling_standardized"}


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_schema(seq_len):
    return pa.schema([
        ("stock_id", pa.string()),
        ("x", pa.list_(pa.float32(), seq_len * len(FEATURES))),
        ("y", pa.float32()),
    ])


def read_sample(path, seq_len, include_target=False):
    columns = ["stock_id", "x", "y"] if include_target else ["stock_id", "x"]
    with path.open("rb") as stream:
        source = pq.ParquetFile(stream)
        if not source.schema_arrow.equals(sample_schema(seq_len)):
            raise ValueError(f"Invalid sample schema: {path}")
        table = source.read(columns=columns)
    stocks = table["stock_id"].to_pylist()
    features = table["x"].combine_chunks().values.to_numpy().copy()
    features = features.reshape(len(stocks), seq_len, len(FEATURES))
    target = table["y"].to_numpy().copy() if include_target else None
    return stocks, features, target


def validate_preprocessed(directory, manifest, plan, settings):
    prefix = manifest.get("dataset_prefix")
    if (manifest.get("version") != 2 or prefix not in {"astgnn/D2", "astgnn/D3", "astgnn/D4"}
            or plan.get("version") != 2 or plan.get("dataset_prefix") != prefix
            or plan.get("split_rule") != SPLIT_RULE):
        raise ValueError("Expected fully preprocessed samples and a matching split plan.")
    path = directory / "preprocessing.json"
    if file_digest(path) != manifest["preprocessing_sha256"]:
        raise ValueError("Preprocessing metadata has changed.")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    params = metadata["config"]
    rolling = metadata["standardization"] == "rolling_history"
    if manifest.get("sample_x") != ("relative_window" if rolling else "fully_preprocessed"):
        raise ValueError("Stored feature state does not match the preprocessing mode.")
    if rolling:
        if prefix != "astgnn/D2":
            raise ValueError("Rolling historical statistics require a D2 dataset.")
        for entry in plan["years"].values():
            statistics = np.asarray(entry["statistics"], dtype=np.float64)
            if (statistics.shape != (4, len(FEATURES)) or not np.isfinite(statistics).all()
                    or (statistics[0] > statistics[1]).any() or (statistics[3] <= 0).any()):
                raise ValueError("Invalid D2 annual preprocessing statistics.")
    elif prefix == "astgnn/D3":
        from dataset.d2.config import FrozenConfig

        config = FrozenConfig(**params)
        if (metadata["standardization"] != config.standardization
                or metadata["stats_file"] != config.stats_file
                or file_digest(directory / config.stats_file) != metadata["stats_sha256"]
                or any(int(year) < 2018 for year in plan["years"])):
            raise ValueError("D3 frozen statistics or prediction years are inconsistent.")
    elif metadata["standardization"] != "cross_section":
        raise ValueError("Expected daily cross-sectional standardization.")
    expected = {
        "training_years": plan["training_years"],
        "min_window_coverage": params["min_window_coverage"],
        "window_normalization": "rolling_standardized" if rolling else "fully_preprocessed",
        "winsorize_mad_multiplier": params["mad_n"],
    }
    if settings != expected or params["training_years"] != plan["training_years"]:
        raise ValueError("Preprocessing or rolling settings differ from the requested configuration.")
    return params


class DailySamples:
    def __init__(self, directory, plan_path, config, *, for_training=False):
        self.directory = Path(directory)
        self.plan_path = Path(plan_path)
        self.manifest_path = self.directory / "manifest.json"
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.rolling_standardized = config.window_normalization == "rolling_standardized"
        self.preprocessed = config.window_normalization in PREPARED_WINDOW_MODES
        settings = {name: getattr(config, name) for name in PREPARATION_SETTINGS}
        if self.preprocessed:
            validate_preprocessed(self.directory, manifest, plan, settings)
            if config.window_fill != "forward":
                raise ValueError("Preprocessed samples already use forward filling.")
        elif manifest.get("version") != 1 or plan.get("version") not in (1, LEGACY_OPENING_YEAR_SPLIT_VERSION):
            raise ValueError("Unsupported daily dataset or split plan version.")
        if for_training:
            calendar = trading_calendar(manifest["calendar"], config.target_start_offset)
            if not uses_opening_year_split(plan) or plan.get("calendar_sha256") != calendar_digest(calendar):
                raise ValueError("Training requires a current opening-year split plan. Run build or all.")
        if file_digest(self.manifest_path) != plan["manifest_sha256"]:
            raise ValueError("The rolling split plan belongs to a different dataset manifest.")
        if manifest["features"] != list(FEATURES) or manifest["seq_len"] != config.seq_len:
            raise ValueError("Prepared feature order or sequence length differs from training config.")
        if manifest["target_offsets"] != [config.target_start_offset, config.target_end_offset]:
            raise ValueError("Prepared target offsets differ from training config.")
        self.seq_len = manifest["seq_len"]
        self.date_keys = manifest["calendar"]
        self.dates = [datetime.strptime(str(day), "%Y%m%d").date() for day in self.date_keys]
        self.day_index = {day: index for index, day in enumerate(self.date_keys)}
        self.stocks = manifest["stocks"]
        self.stock_index = {stock: index for index, stock in enumerate(self.stocks)}
        self.files = manifest["samples"]
        self.years = {int(year): split for year, split in plan["years"].items()}
        self._read = lru_cache(maxsize=2)(self._read_day)
        if self.preprocessed:
            return
        for name, value in settings.items():
            if plan["settings"][name] != value:
                raise ValueError(f"Prepared split setting {name} differs from training config.")
        self.rows_path = self.plan_path.with_name(plan["rows_file"])
        if file_digest(self.rows_path) != plan["rows_sha256"]:
            raise ValueError("Prepared stock row indices have changed.")
        with self.rows_path.open("rb") as stream:
            rows = pq.read_table(stream)
        indexed_rows = rows["rows"].combine_chunks()
        self.row_offsets = indexed_rows.offsets.to_numpy()
        self.row_values = indexed_rows.values.to_numpy()
        self.row_days = {day: index for index, day in enumerate(rows["date"].to_pylist())}

    def select_years(self, first=None, last=None):
        years = range(first if first is not None else min(self.years),
                      (last if last is not None else max(self.years)) + 1)
        if not years or any(year not in self.years for year in years):
            raise ValueError("Requested prediction years are missing from the prepared split plan.")
        return years

    def fingerprints(self, years):
        # Read each selected shard once before a run, including when resuming completed seeds.
        keys = {day for year in years for name in ("train_dates", "validation_dates", "prediction_dates")
                for day in self.years[year][name]}
        for day in sorted(keys):
            path = self.directory / "samples" / f"{day}.parquet"
            if file_digest(path) != self.files[str(day)]["sha256"]:
                raise ValueError(f"Prepared sample has changed: {path}")
        return {"daily_manifest": file_digest(self.manifest_path), "rolling_splits": file_digest(self.plan_path)}

    def _read_day(self, day, include_target):
        key = self.date_keys[day]
        stocks, features, target = read_sample(
            self.directory / "samples" / f"{key}.parquet", self.seq_len, include_target,
        )
        if self.preprocessed:
            ids = torch.tensor([self.stock_index[stock] for stock in stocks], dtype=torch.long)
            if not np.isfinite(features).all() or (ids[1:] <= ids[:-1]).any():
                raise ValueError(f"Invalid preprocessed features or stock order on {key}.")
            labels = torch.from_numpy(target) if include_target else None
            return ids, torch.from_numpy(features), labels
        row = self.row_days[key]
        positions = self.row_values[self.row_offsets[row]:self.row_offsets[row + 1]]
        ids = torch.tensor([self.stock_index[stocks[pos]] for pos in positions], dtype=torch.long)
        values = torch.from_numpy(features[positions])
        labels = torch.from_numpy(target[positions]) if include_target else None
        return ids, values, labels

    def split(self, year, factor_lookback, config):
        entry = self.years[year]
        dates = {key: [self.day_index[day] for day in entry[key]]
                 for key in ("train_dates", "validation_dates", "prediction_dates", "fit_dates")}
        dates["factor_dates"] = dates["train_dates"][entry["factor_start"][str(factor_lookback)]:]
        dates["factor_first_T"] = {
            lookback: self.dates[self.day_index[T]].isoformat() for lookback, T in entry["factor_first_T"].items()
        }
        for key in ("train_purge_dates", "validation_purge_dates"):
            dates[key] = entry[key]
        dates["active_ids"] = torch.tensor([self.stock_index[stock] for stock in entry["active_stocks"]],
                                           dtype=torch.long)
        preprocessor = None
        if (not self.preprocessed or self.rolling_standardized) and entry["statistics"] is not None:
            preprocessor = FeaturePreprocessor(config.winsorize_mad_multiplier)
            preprocessor._statistics = tuple(
                torch.tensor([float("nan") if value is None else value for value in column], dtype=torch.float64)
                for column in entry["statistics"]
            )
        dates["preprocessor"] = preprocessor
        return dates


class PreparedSampleYear:
    def __init__(self, panel, preprocessor, id_map, config, prediction_days):
        self.panel = panel
        self.preprocessor = preprocessor
        self.id_map = id_map
        self.config = config
        self.prediction_days = set(prediction_days)
        self.forward_fill = config.window_fill == "forward"
        self.relative_to_end = config.window_normalization == "relative_to_end"

    def _read(self, day):
        return self.panel._read(day, day not in self.prediction_days)

    def pool_rows(self, day):
        return self._read(day)[0]

    def labels(self, day):
        ids, _, target = self._read(day)
        if target is None:
            raise ValueError("Prediction batches have no supervision.")
        return self.id_map[ids], target, torch.isfinite(target)

    def window(self, day, ids):
        available, raw, _ = self._read(day)
        if self.panel.preprocessed:
            if not torch.equal(available, ids):
                positions = torch.searchsorted(available, ids)
                if (positions >= available.numel()).any() or not torch.equal(available[positions], ids):
                    raise ValueError("Requested stock missing from the prepared cross-section.")
                raw = raw[positions]
            return self.preprocessor.transform(raw) if self.panel.rolling_standardized else raw
        features = raw.clone() if self.relative_to_end else self.preprocessor.transform(raw)
        if not self.relative_to_end and self.forward_fill:
            features.masked_fill_(~torch.isfinite(raw), torch.nan)
        if ids.numel() != available.numel():
            features = features[torch.searchsorted(available, ids)]
        return finish_window(features, self.relative_to_end, self.forward_fill)


def open_daily_samples(data, split_plan, config):
    if split_plan is None and not data.is_dir():
        if config.window_normalization in PREPARED_WINDOW_MODES:
            raise ValueError("Preprocessed inputs require a dataset directory and --split-plan.")
        return None
    if split_plan is None or not data.is_dir():
        raise ValueError("Daily samples require a dataset directory and --split-plan.")
    return DailySamples(data, split_plan, config, for_training=True)

