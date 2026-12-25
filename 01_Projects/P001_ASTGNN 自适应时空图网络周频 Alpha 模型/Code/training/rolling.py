"""Assign decision dates to rolling periods by their opening dates."""

from bisect import bisect_left, bisect_right
import hashlib
import json
from pathlib import Path
from struct import iter_unpack


SPLIT_RULE = "opening_year_with_training_warmup"
LEGACY_OPENING_YEAR_SPLIT_VERSION = 2
MARKET_CALENDAR = Path(__file__).resolve().parents[1] / "dataset/data/LX_GEN_TIME_TRADEDAY/tradeDay.dat"


def uses_opening_year_split(plan):
    if plan.get("version") == LEGACY_OPENING_YEAR_SPLIT_VERSION:
        return True
    return plan.get("version") == 1 and plan.get("split_rule") == SPLIT_RULE


def matches_split(plan, manifest_digest, market_digest, settings, years):
    return (
        uses_opening_year_split(plan)
        and plan.get("manifest_sha256") == manifest_digest
        and plan.get("calendar_sha256") == market_digest
        and plan.get("settings") == settings
        and years.issubset(plan.get("years", {}))
    )


def default_split_name(split_dir, first_year, last_year, settings, manifest_digest=None, market_digest=None):
    name = f"rolling_{first_year}_{last_year}"
    path = split_dir / f"{name}.json"
    if manifest_digest is None or not path.is_file():
        return name

    plan = json.loads(path.read_text(encoding="utf-8-sig"))
    years = {str(year) for year in range(first_year, last_year + 1)}
    if matches_split(plan, manifest_digest, market_digest, settings, years):
        return name

    # 同名清单可能仍被历史实验引用，按本次切分内容生成后缀。
    identity = {"manifest": manifest_digest, "calendar": market_digest, "settings": settings, "rule": SPLIT_RULE}
    suffix = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    return f"{name}_{suffix}"


def date_key(T):
    return T.year * 10000 + T.month * 100 + T.day


def trading_calendar(available_dates, opening_offset):
    """Use the market schedule to place B even when only the prices through T are available."""
    if not MARKET_CALENDAR.is_file():
        return available_dates

    scheduled = sorted({T for T, in iter_unpack("<I", MARKET_CALENDAR.read_bytes())})
    if not scheduled or available_dates[-1] < scheduled[0] or available_dates[0] > scheduled[-1]:
        return available_dates

    first = bisect_left(scheduled, available_dates[0])
    stop = bisect_right(scheduled, available_dates[-1])
    observed_first = bisect_left(available_dates, scheduled[0])
    observed_stop = bisect_right(available_dates, scheduled[-1])
    if scheduled[first:stop] != available_dates[observed_first:observed_stop]:
        raise ValueError("The panel dates disagree with the market calendar within the observed interval.")

    first_year = available_dates[0] // 10000
    year_start = bisect_left(scheduled, first_year * 10000 + 101)
    return scheduled[year_start:first] + available_dates + scheduled[stop:stop + opening_offset]


def calendar_digest(calendar):
    return hashlib.sha256(",".join(map(str, calendar)).encode("ascii")).hexdigest()


def latest_opening_year(dates, opening_offset):
    return trading_calendar([date_key(T) for T in dates], opening_offset)[-1] // 10000


def rolling_dates(available_dates, calendar, year, training_years, seq_len, opening_offset, selling_offset):
    first_year = year - training_years - 1
    first_training_B, first_validation_B, first_prediction_B = (
        bisect_left(calendar, B_year * 10000 + 101) for B_year in (first_year, year - 1, year)
    )
    if first_training_B >= len(calendar) or calendar[first_training_B] // 10000 != first_year:
        raise ValueError(f"Missing trading calendar for the first training year {first_year}.")
    if calendar[first_training_B] < available_dates[0]:
        raise ValueError(f"Missing training history starting on {calendar[first_training_B]} for {year}.")

    first_training_T = first_training_B + seq_len - 1
    # 收益截止日取本段最后一个 B 与下一段第一个 T 中较早的一天。
    train_cutoff = min(first_validation_B - 1, first_validation_B - opening_offset)
    valid_cutoff = min(first_prediction_B - 1, first_prediction_B - opening_offset)
    last_available_T = available_dates[-1]
    last_available = bisect_right(calendar, last_available_T) - 1
    fit_dates = calendar[first_training_B:min(train_cutoff, last_available) + 1]
    train_dates, validation_dates, prediction_dates = [], [], []
    train_purge_dates, validation_purge_dates = [], []

    for T_index in range(first_training_T, min(last_available + 1, len(calendar) - opening_offset)):
        T = calendar[T_index]
        B = calendar[T_index + opening_offset]
        B_year = B // 10000
        if B_year > year:
            break
        if B_year == year:
            prediction_dates.append(T)
            continue

        if B_year == year - 1:
            dates, purged, cutoff = validation_dates, validation_purge_dates, valid_cutoff
        else:
            dates, purged, cutoff = train_dates, train_purge_dates, train_cutoff
        S_index = T_index + selling_offset
        S = calendar[S_index] if S_index < len(calendar) else None
        # 即使 S 尚未出现在行情中，也能用交易日偏移判断标签是否跨界。
        if S_index > cutoff:
            purged.append(T)
        elif S is not None and S <= last_available_T:
            dates.append(T)

    if not train_dates or not validation_dates or not prediction_dates:
        raise ValueError(f"Incomplete training, validation or prediction dates for opening year {year}.")

    factor_first_T = {
        str(lookback): calendar[max(first_training_T, bisect_left(calendar, (year - 1 - lookback) * 10000 + 101)
                                                   - opening_offset)]
        for lookback in range(1, training_years + 1)
    }
    return {
        "fit_dates": fit_dates,
        "train_dates": train_dates,
        "validation_dates": validation_dates,
        "prediction_dates": prediction_dates,
        "train_purge_dates": train_purge_dates,
        "validation_purge_dates": validation_purge_dates,
        "factor_first_T": factor_first_T,
        "factor_start": {lookback: bisect_left(train_dates, T) for lookback, T in factor_first_T.items()},
    }
