"""按决策日处理 [股票数, 窗口长度, 行情字段数] 的原始窗口。"""

import numpy as np

from dataset.day import FEATURES
from .config import DatasetConfig


CLOSE = FEATURES.index("close")
VOLUME = FEATURES.index("volume")


def fill_and_filter_window(raw: np.ndarray, config: DatasetConfig):
    # 参考值必须取自 T 日本身，不能由历史填充值替代。
    reference = raw[:, -1, [CLOSE, VOLUME]]
    keep = (np.isfinite(reference) & (reference > 0)).all(axis=1)
    complete = np.isfinite(raw).all(axis=2)
    keep &= complete[:, 0] & (complete.mean(axis=1) >= config.min_window_coverage)

    # 任一字段缺失时整根 K 线前向填充，距离上一个完整位置即为连续缺失长度。
    steps = np.arange(raw.shape[1])
    previous = np.maximum.accumulate(np.where(complete, steps, -1), axis=1)
    keep &= (steps - previous).max(axis=1) <= config.max_consecutive_missing
    rows = np.flatnonzero(keep)
    filled = raw[rows[:, None], previous[rows]].astype(np.float64)
    return rows, filled


def normalize_kline_window(window: np.ndarray) -> np.ndarray:
    result = window.astype(np.float64, copy=True)
    result[:, :, :VOLUME] /= window[:, -1, CLOSE][:, None, None]
    result[:, :, VOLUME] /= window[:, -1, VOLUME][:, None]
    return result


def standardize_cross_section(values: np.ndarray, config: DatasetConfig) -> np.ndarray:
    """每个时间位置、每个字段分别沿股票轴去极值和标准化。"""
    if len(values) < 2:
        return np.zeros_like(values, dtype=np.float32)
    if len(values) >= 3:
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0)
        width = np.where(mad > 1e-12, config.mad_scale * config.mad_n * mad, np.inf)
        values = np.clip(values, median - width, median + width)

    mean = values.mean(axis=0)
    std = values.std(axis=0)
    # T 日相对收盘价和相对成交量均为 1，常量列输出 0。
    result = np.zeros_like(values)
    np.divide(values - mean, std, out=result, where=std >= config.std_threshold)
    return result.astype(np.float32)


def relative_window(raw: np.ndarray, config: DatasetConfig):
    """拟合和转换共用同一套截面筛选、填充与相对化。"""
    rows, filled = fill_and_filter_window(raw, config)
    if len(rows) < 2:
        # 无有效股票截面的交易日仍然保留在日历中。
        rows = rows[:0]
        filled = filled[:0]
    return rows, normalize_kline_window(filled)
