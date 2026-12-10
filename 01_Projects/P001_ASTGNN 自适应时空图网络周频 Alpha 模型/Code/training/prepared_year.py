from copy import copy

import torch

from training.performance import span


class NormalizedDays:
    """Normalize each observed row once, on its first use in this validation year."""

    def __init__(self, daily, preprocessor):
        self.daily = daily
        self.preprocessor = preprocessor
        self.cache = {}

    def __getitem__(self, day):
        with span("normalized_cache_access", "sample"):
            if day not in self.cache:
                with span("daily_transform_cache_miss", "sample"):
                    self.cache[day] = self.preprocessor.transform(self.daily[day])
            return self.cache[day]


class PreparedYear:
    def __init__(self, panel, preprocessor, id_map, config):
        self.panel = panel
        self.normalized_panel = copy(panel)
        self.normalized_panel.daily = NormalizedDays(panel.daily, preprocessor)
        self.id_map = id_map
        self.config = config
        self.supervision = {}
        self.complete_rows = {}
        self.window_eligibility = {}

    def coverage_mask(self, day):
        if day not in self.window_eligibility:
            ids = self.panel.pool_rows(day)
            minimum = getattr(self.config, "min_window_coverage", 0.8)
            if minimum == 0:
                self.window_eligibility[day] = torch.ones_like(ids, dtype=torch.bool)
            else:
                complete_days = torch.zeros_like(ids)
                first = max(0, day - self.config.seq_len + 1)
                for history_day in range(first, day + 1):
                    if history_day not in self.complete_rows:
                        features = self.panel.daily[history_day]
                        complete = torch.isfinite(features).all(dim=1)
                        self.complete_rows[history_day] = self.panel.stock_rows[history_day][complete]
                    complete_days += torch.isin(ids, self.complete_rows[history_day], assume_unique=True)
                # Divide by the full window so dates before panel coverage count as missing.
                self.window_eligibility[day] = complete_days.to(torch.float64) / self.config.seq_len >= minimum
        return self.window_eligibility[day]

    def pool_rows(self, day):
        return self.panel.pool_rows(day)[self.coverage_mask(day)]

    def labels(self, day):
        with span("label_cache_access", "sample"):
            if day not in self.supervision:
                keep = self.coverage_mask(day)
                ids = self.panel.pool_rows(day)[keep]
                target = self.panel.pool_targets[day][keep]
                with span("mask_and_model_ids_cache_miss", "sample"):
                    self.supervision[day] = self.id_map[ids], target, torch.isfinite(target)
            return self.supervision[day]

    def window(self, day, ids):
        _, features = self.normalized_panel.window(day, self.config.seq_len, ids)
        # DayPanel uses NaN for absent observations and leading padding.
        with span("window_fill_missing", "sample"):
            return features.masked_fill_(features.isnan(), 0)
