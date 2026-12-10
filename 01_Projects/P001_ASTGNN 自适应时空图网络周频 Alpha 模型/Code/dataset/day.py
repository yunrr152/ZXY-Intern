from time import perf_counter

import torch

from training.performance import span


# 模型使用的六个输入特征（高开低收，VWAP，成交量），按此顺序排列。
FEATURES = ("high", "open", "low", "close", "vwap", "volume")


class DayPanel:
    """Full daily observations plus an aligned, time-varying stock-pool mask."""

    def __init__(self, path, logger=None):
        import pyarrow as pa
        import pyarrow.parquet as pq

        panel_started = perf_counter()
        observations = {}
        columns = ("date", "stock_id", *FEATURES, "in_pool", "target_return")
        with span("panel_parquet_parse_validate"):
            with pq.ParquetFile(path) as source:
                schema = source.schema_arrow
                missing = set(columns).difference(schema.names)
                if missing:
                    raise ValueError(f"Missing Parquet columns: {', '.join(sorted(missing))}")
                metadata = schema.metadata or {}
                try:
                    self.target_offsets = (int(metadata[b"target_start_offset"]),
                                           int(metadata[b"target_end_offset"]))
                except (KeyError, ValueError) as error:
                    raise ValueError("Missing or invalid target offset metadata.") from error
                if not (0 < self.target_offsets[0] < self.target_offsets[1]):
                    raise ValueError("Invalid target offset metadata.")
                if not (
                    pa.types.is_date(schema.field("date").type)
                    and pa.types.is_string(schema.field("stock_id").type)
                    and pa.types.is_boolean(schema.field("in_pool").type)
                    and pa.types.is_floating(schema.field("target_return").type)
                    and all(pa.types.is_floating(schema.field(name).type) for name in FEATURES)
                ):
                    raise ValueError("Invalid data types in day-panel Parquet schema.")
                for batch in source.iter_batches(columns=columns):
                    values = batch.to_pydict()
                    features = (values[name] for name in FEATURES)
                    for day, stock, in_pool, target, *raw in zip(
                        values["date"], values["stock_id"], values["in_pool"], values["target_return"], *features
                    ):
                        if day is None or not stock or in_pool is None:
                            raise ValueError("Day panel contains a missing date, stock_id, or in_pool.")
                        daily = observations.setdefault(day, {})
                        if stock in daily:
                            raise ValueError(f"Duplicate day-panel key: {day}, {stock}")
                        daily[stock] = (
                            [float("nan") if value is None else value for value in raw],
                            in_pool,
                            float("nan") if target is None else target,
                        )
        if not observations:
            raise ValueError("The day Parquet contains no observations.")

        tensor_started = perf_counter()
        with span("panel_tensor_build"):
            self.dates = sorted(observations)
            self.stocks = sorted({stock for daily in observations.values() for stock in daily})
            index = {stock: i for i, stock in enumerate(self.stocks)}
            self.daily = []
            self.pool_targets = []
            self.stock_rows = []
            self.pool_stock_rows = []
            for day in self.dates:
                daily = observations[day]
                ids = sorted(index[stock] for stock in daily)
                self.daily.append(
                    torch.tensor([daily[self.stocks[i]][0] for i in ids], dtype=torch.float32)
                )
                self.stock_rows.append(torch.tensor(ids, dtype=torch.long)) #记录N
                pool_ids = sorted(index[stock] for stock in daily if daily[stock][1])
                self.pool_stock_rows.append(torch.tensor(pool_ids, dtype=torch.long))
                self.pool_targets.append(
                    torch.tensor([daily[self.stocks[i]][2] for i in pool_ids], dtype=torch.float32)
                )
        self._report(f"Loaded {len(self.dates):,} dates and {len(self.stocks):,} stocks.", logger)
        self._report(
            f"Panel tensors built in {perf_counter() - tensor_started:.1f}s; "
            f"total load time {perf_counter() - panel_started:.1f}s.",
            logger,
        )

    @staticmethod
    def _report(message, logger):
        print(message)
        if logger is not None:
            logger.info(message)

    # 返回第 end 个交易日属于 advanceWholeMarketNew 的股票全局 ID。
    def pool_rows(self, end):
        return self.pool_stock_rows[end]

    # 返回当日池内股票的完整原始行情，用于只在训练期池内样本上拟合预处理参数。
    def pool_features(self, end):
        ids = self.pool_stock_rows[end]
        positions = torch.searchsorted(self.stock_rows[end], ids)
        return self.daily[end][positions]

    # 按股票对齐历史窗口，缺失观测保留为 NaN。
    def window(self, end, length, stock_ids=None):
        ids = self.stock_rows[end] if stock_ids is None else stock_ids
        if ids.ndim != 1:
            raise ValueError("stock_ids must be a one-dimensional tensor.")
        with span("stock_position_map", "sample"):
            positions = torch.full((len(self.stocks),), -1, dtype=torch.long) #-1初始化，这只股票不在当前交易日的股票集合中，或者尚未找到对应位置。
            positions[ids] = torch.arange(ids.numel())
        with span("window_allocate", "sample"):
            window = torch.full((ids.numel(), length, len(FEATURES)), float("nan"))
        for step, day in enumerate(range(max(0, end - length + 1), end + 1), max(0, length - end - 1)):
            with span("historical_stock_match", "sample"):
                rows = positions[self.stock_rows[day]]
                present = rows >= 0
            features = self.daily[day]
            with span("historical_extract_write", "sample"):
                window[rows[present], step] = features[present]
        return ids, window

    def validate_target_offsets(self, start_offset, end_offset):
        if self.target_offsets != (start_offset, end_offset):
            raise ValueError(
                f"Day panel target offsets {self.target_offsets} differ from configured "
                f"offsets {(start_offset, end_offset)}. Rebuild the panel with the configured offsets."
            )
