from copy import copy

import torch

from dataset.day import FEATURES
from training.performance import span


CLOSE_INDEX = FEATURES.index("close")
VOLUME_INDEX = FEATURES.index("volume")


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
        self.forward_fill = getattr(config, "window_fill", "forward") == "forward"
        self.relative_to_end = getattr(config, "window_normalization", "standardized") == "relative_to_end"
        self.window_panel = panel
        if not self.relative_to_end:
            self.window_panel = copy(panel)
            self.window_panel.daily = NormalizedDays(panel.daily, preprocessor, self.forward_fill)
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
                eligible = first_complete & enough_days
                if self.relative_to_end:
                    denominators = self.panel.pool_features(day)[:, [CLOSE_INDEX, VOLUME_INDEX]]
                    eligible &= (torch.isfinite(denominators) & (denominators > 0)).all(dim=1)
                self.window_eligibility[day] = eligible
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
        _, features = self.window_panel.window(day, self.config.seq_len, ids)
        return finish_window(features, self.relative_to_end, self.forward_fill)


def finish_window(features, relative_to_end, forward_fill):
    if relative_to_end:
        # Read T-day denominators before modifying the final time step.
        denominators = features[:, -1, [CLOSE_INDEX, VOLUME_INDEX]]
        features[:, :, :VOLUME_INDEX].div_(denominators[:, 0, None, None])
        features[:, :, VOLUME_INDEX].div_(denominators[:, 1, None])
        features.masked_fill_(~torch.isfinite(features), torch.nan)
    with span("window_fill_missing", "sample"):
        if forward_fill:
            for step in range(1, features.size(1)):
                current = features[:, step]
                features[:, step] = torch.where(current.isnan(), features[:, step - 1], current)
            return features
        return features.masked_fill_(features.isnan(), 0)
