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

    def labels(self, day):
        with span("label_cache_access", "sample"):
            if day not in self.supervision:
                ids = self.panel.pool_rows(day)
                with span("target_cache_miss", "sample"):
                    target = self.panel.target(
                        day, ids, self.config.target_start_offset, self.config.target_end_offset
                    )
                with span("mask_and_model_ids_cache_miss", "sample"):
                    self.supervision[day] = self.id_map[ids], target, torch.isfinite(target)
            return self.supervision[day]

    def window(self, day, ids):
        _, features = self.normalized_panel.window(day, self.config.seq_len, ids)
        # DayPanel uses NaN for absent observations and leading padding.
        with span("window_fill_missing", "sample"):
            return features.masked_fill_(features.isnan(), 0)
