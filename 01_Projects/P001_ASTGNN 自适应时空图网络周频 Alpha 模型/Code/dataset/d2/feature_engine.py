import numpy as np

from dataset.day import FEATURES
from .config import DatasetConfig
from .preprocessing import fill_and_filter_window, normalize_kline_window, standardize_cross_section


class DayFeatureEngine:
    """仅以决策日可见行情选择股票，最后按相同行号提取标签。"""

    def __init__(self, config: DatasetConfig):
        self.config = config

    def compute_day(self, stocks, raw, targets):
        if raw.shape != (len(stocks), self.config.seq_len, len(FEATURES)) or len(targets) != len(stocks):
            raise ValueError("股票、行情窗口与标签未对齐。")
        rows, filled = fill_and_filter_window(raw, self.config)
        # 单股无法构成有效截面，保留空日以维持交易日历。
        if len(rows) < 2:
            rows = rows[:0]
            filled = filled[:0]
        relative = normalize_kline_window(filled)
        features = standardize_cross_section(relative, self.config)
        if not np.isfinite(features).all():
            raise ValueError("D2 特征处理后仍存在非有限值。")
        return [stocks[i] for i in rows], features, targets[rows]
