from copy import copy

import torch

from training.performance import span


class NormalizedDays:
    """Normalize each observed row once, on its first use in this validation year."""

    def __init__(self, daily, preprocessor, preserve_missing=False):
        self.daily = daily
        self.preprocessor = preprocessor
        self.cache = {}
        self.preserve_missing = preserve_missing

    def __getitem__(self, day):
        with span("normalized_cache_access", "sample"):
            if day not in self.cache:
                with span("daily_transform_cache_miss", "sample"):
                    raw = self.daily[day]
                    values = self.preprocessor.transform(raw)
                    if self.preserve_missing:
                        values = values.masked_fill(~torch.isfinite(raw), torch.nan)
                    self.cache[day] = values
            return self.cache[day]


class PreparedYear:
    def __init__(self, panel, preprocessor, id_map, config):
        self.panel = panel
        self.normalized_panel = copy(panel)
        self.forward_fill = getattr(config, "window_fill", "forward") == "forward"
        self.normalized_panel.daily = NormalizedDays(panel.daily, preprocessor, self.forward_fill)
        self.id_map = id_map
        self.config = config
        self.supervision = {}
        self.complete_rows = {}
        self.window_eligibility = {}

    def coverage_mask(self, day):
        if day not in self.window_eligibility:
            ids = self.panel.pool_rows(day)
            minimum = getattr(self.config, "min_window_coverage", 0.8)
            first = day - self.config.seq_len + 1
            if first < 0 or not ids.numel():
                self.window_eligibility[day] = torch.zeros_like(ids, dtype=torch.bool)
            else:
                complete_days = torch.zeros_like(ids)
                for history_day in range(first, day + 1):
                    if history_day not in self.complete_rows:
                        features = self.panel.daily[history_day]
                        complete = torch.isfinite(features).all(dim=1)
                        self.complete_rows[history_day] = self.panel.stock_rows[history_day][complete]
                    present = torch.isin(ids, self.complete_rows[history_day], assume_unique=True)
                    if history_day == first:
                        first_complete = present
                    complete_days += present
                enough_days = complete_days.to(torch.float64) / self.config.seq_len >= minimum
                self.window_eligibility[day] = first_complete & enough_days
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
            if self.forward_fill:
                for step in range(1, features.size(1)):
                    current = features[:, step]
                    features[:, step] = torch.where(current.isnan(), features[:, step - 1], current)
                return features
            return features.masked_fill_(features.isnan(), 0)
