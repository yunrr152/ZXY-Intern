"""按特征拟合历史窗口的 MAD 截尾和标准化参数。"""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from dataset.day import FEATURES
from .config import FrozenConfig
from .preprocessing import relative_window


class WindowCache:
    """One chronological file per feature. Offsets count stock × position values."""

    def __init__(self, directory, dtype):
        self.paths = [Path(directory) / f"{name}.bin" for name in FEATURES]
        self.dtype = np.dtype(dtype)
        self.offsets = {}
        self.count = 0

    @contextmanager
    def writer(self):
        with ExitStack() as stack:
            self.streams = [stack.enter_context(path.open("xb")) for path in self.paths]
            yield self.append

    def append(self, day, window):
        if not np.isfinite(window).all():
            raise ValueError("Invalid relative window in the statistics period.")
        start = self.count
        self.count += window.shape[0] * window.shape[1]
        self.offsets[day] = start, self.count
        for index, stream in enumerate(self.streams):
            stream.write(np.ascontiguousarray(window[:, :, index], dtype=self.dtype).tobytes())

    def fit(self, dates, config):
        # Each rolling period is a contiguous subsequence of the sorted union.
        start = stop = self.offsets[dates[0]][0] if dates else 0
        for day in dates:
            left, right = self.offsets[day]
            if left != stop:
                raise ValueError("Non-contiguous statistics period.")
            stop = right
        count = stop - start
        if count < 3:
            raise ValueError("历史标准化的有效观测不足。")
        values = np.empty(count, dtype=np.float64)
        columns = []
        for path in self.paths:
            with path.open("rb") as stream:
                columns.append(_fit_column(stream, start, self.dtype, values, config))
        if not np.isfinite(columns).all():
            raise ValueError("Invalid historical statistics.")
        median, mad, mean, std = np.asarray(columns).T
        return dict(median=median, mad=mad, mean=mean, std=std), count


def _fit_column(stream, start, dtype, values, config):
    # Restore chronological order after in-place selection, before float64 reductions.
    def load():
        stream.seek(start * dtype.itemsize)
        block = 1 << 20
        for i in range(0, len(values), block):
            dest = values[i:i + block]
            data = np.fromfile(stream, dtype=dtype, count=len(dest))
            if data.size != dest.size:
                raise EOFError("Truncated statistics cache.")
            dest[:] = data

    load()
    median = np.median(values, overwrite_input=True)
    np.subtract(values, median, out=values)
    np.abs(values, out=values)
    mad = np.median(values, overwrite_input=True)

    load()
    if mad > 1e-12:
        width = config.mad_n * config.mad_scale * mad
        np.clip(values, median - width, median + width, out=values)
    mean = values.mean()
    np.subtract(values, mean, out=values)
    np.square(values, out=values)
    std = np.sqrt(values.mean())
    return median, mad, mean, std


def fit_frozen_stats(stage: Path, manifest, config: FrozenConfig, window_at):
    dates = manifest["calendar"]
    # 30 日窗口的起点和决策日必须同时落在基准期。拟合时只读 X。
    fit_indices = [
        i for i in range(config.seq_len - 1, len(dates))
        if dates[i - config.seq_len + 1] >= config.fit_start and dates[i] <= config.fit_end
    ]
    if (not fit_indices or dates[0] // 100 > config.fit_start // 100
            or dates[-1] // 100 < config.fit_end // 100):
        raise ValueError("面板未覆盖 D3 基准期。")

    with TemporaryDirectory(dir=stage) as temporary:
        cache = WindowCache(temporary, np.float64)
        with cache.writer() as append:
            for i in tqdm(fit_indices, desc="Fitting D3 statistics"):
                append(dates[i], relative_window(window_at(i)[1], config)[1])
        stats, count = cache.fit([dates[i] for i in fit_indices], config)
    np.savez(
        stage / config.stats_file, **stats, features=FEATURES, observations=count,
        fit_start=config.fit_start, fit_end=config.fit_end, seq_len=config.seq_len,
        mad_n=config.mad_n, mad_scale=config.mad_scale, std_threshold=config.std_threshold,
        source_panel_sha256=manifest["source_panel_sha256"],
    )
    return stats


def apply_frozen_stats(values, stats, config: FrozenConfig):
    mad = stats["mad"]
    width = np.where(mad > 1e-12, config.mad_n * config.mad_scale * mad, np.inf)
    clipped = np.clip(values, stats["median"] - width, stats["median"] + width)
    scale = np.where(stats["std"] >= config.std_threshold, stats["std"], 1.0)
    return ((clipped - stats["mean"]) / scale).astype(np.float32)
