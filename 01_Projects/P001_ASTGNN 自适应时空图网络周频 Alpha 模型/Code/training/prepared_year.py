from copy import copy

import torch


class NormalizedDays:
    """Normalize each observed row once, on its first use in this validation year."""

    def __init__(self, daily, preprocessor):
        self.daily = daily
        self.preprocessor = preprocessor
        self.cache = {}

    def __getitem__(self, day):
        if day not in self.cache:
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
        if day not in self.supervision:
            ids = self.panel.pool_rows(day)
            target = self.panel.target(
                day, ids, self.config.target_start_offset, self.config.target_end_offset
            )
            self.supervision[day] = self.id_map[ids], target, torch.isfinite(target)
        return self.supervision[day]

    def window(self, day, ids):
        _, features = self.normalized_panel.window(day, self.config.seq_len, ids)
        # DayPanel uses NaN for absent observations and leading padding.
        return features.masked_fill_(features.isnan(), 0)
