import numpy as np

from dataset.day import FEATURES
from .config import DatasetConfig, FrozenConfig, RollingConfig
from .frozen_stats import apply_frozen_stats
from .preprocessing import relative_window, standardize_cross_section


class DayFeatureEngine:
    """仅以决策日可见行情选择股票，最后按相同行号提取标签。"""

    def __init__(self, config: DatasetConfig, stats=None):
        if isinstance(config, FrozenConfig) != (stats is not None):
            raise ValueError("预处理模式与冻结统计量不匹配。")
        self.stats = stats
        self.config = config

    def compute_day(self, stocks, raw, targets):
        if raw.shape != (len(stocks), self.config.seq_len, len(FEATURES)) or len(targets) != len(stocks):
            raise ValueError("股票、行情窗口与标签未对齐。")
        rows, relative = relative_window(raw, self.config)
        if self.stats is not None:
            features = apply_frozen_stats(relative, self.stats, self.config)
        elif isinstance(self.config, RollingConfig):
            features = relative.astype(np.float32)
        else:
            features = standardize_cross_section(relative, self.config)
        if not np.isfinite(features).all():
            raise ValueError("特征处理后仍存在非有限值。")
        return [stocks[i] for i in rows], features, targets[rows]
