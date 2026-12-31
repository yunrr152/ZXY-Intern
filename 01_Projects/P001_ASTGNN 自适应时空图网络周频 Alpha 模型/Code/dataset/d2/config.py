from dataclasses import dataclass
from pathlib import Path


DATASET_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL = DATASET_ROOT / "output/day_panel_2006_2026_labeled.parquet"
DEFAULT_OUTPUT = DATASET_ROOT / "astgnn/D4/P1"


@dataclass(frozen=True)
class DatasetConfig:
    dataset_prefix = "astgnn/D4"
    standardization = "cross_section"

    seq_len: int = 30
    target_start_offset: int = 1
    target_end_offset: int = 11
    training_years: int = 10
    first_prediction_year: int = 2018
    last_prediction_year: int = 2026
    max_consecutive_missing: int = 2
    min_window_coverage: float = 0.8
    mad_n: float = 3.0
    mad_scale: float = 1.4826
    std_threshold: float = 1e-4

    def __post_init__(self):
        if self.seq_len < 1 or self.training_years < 1:
            raise ValueError("窗口长度和训练年数必须为正。")
        if not 0 < self.target_start_offset < self.target_end_offset:
            raise ValueError("标签起止偏移无效。")
        if not self.training_years + 1 < self.first_prediction_year <= self.last_prediction_year < 9999:
            raise ValueError("滚动预测年份无效。")
        if self.max_consecutive_missing < 0 or not 0 <= self.min_window_coverage <= 1:
            raise ValueError("窗口缺失值参数无效。")
        if not all(0 < value < float("inf") for value in (self.mad_n, self.mad_scale, self.std_threshold)):
            raise ValueError("截尾参数和标准差阈值必须为有限正数。")


@dataclass(frozen=True)
class RollingConfig(DatasetConfig):
    dataset_prefix = "astgnn/D2"
    standardization = "rolling_history"
    mad_n: float = 7.0
    mad_scale: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.mad_scale != 1:
            raise ValueError("D2 使用未经尺度修正的 MAD。")


@dataclass(frozen=True)
class FrozenConfig(DatasetConfig):
    """D3 仅使用 2007 至 2016 年的窗口，所有预测年共用一组参数。"""

    dataset_prefix = "astgnn/D3"
    standardization = "frozen"
    stats_file = "frozen_stats_2007_2016.npz"
    fit_start: int = 20070101
    fit_end: int = 20161231
    mad_n: float = 7.0
    mad_scale: float = 1.0
    std_threshold: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        if (self.fit_start, self.fit_end) != (20070101, 20161231):
            raise ValueError("D3 基准期固定为 2007 至 2016 年。")
        if self.first_prediction_year < 2018:
            raise ValueError("D3 验证年份须晚于 2016 年。")
