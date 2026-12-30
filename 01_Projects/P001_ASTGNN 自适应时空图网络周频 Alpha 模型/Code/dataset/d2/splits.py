from training.rolling import SPLIT_RULE, calendar_digest, rolling_dates, trading_calendar

from .config import DatasetConfig


def make_splits(dates, config: DatasetConfig):
    calendar = trading_calendar(dates, config.target_start_offset)
    years = {}
    for year in range(config.first_prediction_year, config.last_prediction_year + 1):
        years[str(year)] = rolling_dates(
            dates, calendar, year, config.training_years, config.seq_len,
            config.target_start_offset, config.target_end_offset,
        )
    return {
        "version": 2,
        "dataset_prefix": "astgnn/D2",
        "split_rule": SPLIT_RULE,
        "calendar_sha256": calendar_digest(calendar),
        "training_years": config.training_years,
        "years": years,
    }


def attach_active_stocks(plan, stocks_by_date):
    # 仅用该轮训练期实际出现的股票建立节点映射。
    for year, entry in plan["years"].items():
        active = set()
        for day in entry["train_dates"]:
            active.update(stocks_by_date[day])
        if not active:
            raise ValueError(f"{year} 年对应训练期没有有效的 D2 样本。")
        entry["active_stocks"] = sorted(active)
        for phase in ("validation_dates", "prediction_dates"):
            if not any(stocks_by_date[day] for day in entry[phase]):
                raise ValueError(f"{year} 年 {phase} 没有有效的 D2 样本。")
