from bisect import bisect_left
import math

import numpy as np


def require_lightgbm():
    try:
        import lightgbm
    except ModuleNotFoundError as error:
        if error.name != "lightgbm":
            raise
        raise RuntimeError(
            "lgbols requires LightGBM. Install the dependencies in requirements.txt."
        ) from error
    return lightgbm


# 用冻结网络生成的弱因子拟合 LightGBM 的平方误差回归树。
def relevance_labels(targets, groups):
    if not groups or any(size <= 0 for size in groups) or sum(groups) != len(targets):
        raise ValueError("Ranking groups must cover all labeled rows.")
    labels = np.empty(len(targets), dtype=np.int32)
    start = 0
    for size in groups:
        end = start + size
        values = targets[start:end]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite ranking labels.")
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        midpoint = counts.cumsum() - (counts + 1) / 2
        labels[start:end] = (5 * midpoint / size).astype(np.int32)[inverse]
        start = end
    return labels


def fit_lgbols(factors, targets, config, *, validation_factors, validation_targets,
               groups=None, validation_groups=None):
    lightgbm = require_lightgbm()
    #转换数据格式为Numpy数组，训练数据封装Z和Y
    ranking = config.lgbols_objective == "lambdarank"
    metric = "ndcg" if ranking else "l2"
    labels, valid_labels = targets.numpy(), validation_targets.numpy()
    options = {}
    if minimum := getattr(config, "lgbols_min_data_in_leaf", 0):
        options["min_data_in_leaf"] = minimum
    cutoff = getattr(config, "lgbols_ndcg_at", 50)
    if ranking:
        labels = relevance_labels(labels, groups)
        valid_labels = relevance_labels(valid_labels, validation_groups)
        options["eval_at"] = [cutoff]
        options["lambdarank_truncation_level"] = cutoff + 3
    dataset = lightgbm.Dataset(factors.numpy(), label=labels, group=groups if ranking else None)
    validation = lightgbm.Dataset(
        validation_factors.numpy(), label=valid_labels, reference=dataset,
        group=validation_groups if ranking else None,
    )
    evaluations = {}
    booster = lightgbm.train(
        {
            "boosting_type": config.lgbols_boosting_type,
            "objective": config.lgbols_objective,
            "metric": metric,
            **options,
            "learning_rate": config.lgbols_learning_rate,
            "num_leaves": config.lgbols_num_leaves,
            "seed": config.random_seed,
            "num_threads": config.lgbols_num_threads,
            "verbosity": config.lgbols_verbosity,
        },
        dataset,
        num_boost_round=config.lgbols_num_boost_round,
        valid_sets=[validation],
        valid_names=["validation"],
        callbacks=[lightgbm.record_evaluation(evaluations)],
    )
    metric = f"ndcg@{cutoff}" if ranking else metric
    losses = evaluations["validation"][metric]
    if not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError(f"Non-finite LightGBM validation {metric}.")
    best_index = (max if ranking else min)(range(len(losses)), key=losses.__getitem__)
    return booster, best_index + 1, metric, losses[best_index]


def fit_factor_blocks(training, validation, validation_year, config):
    features, targets, dates, groups = training
    first = bisect_left(dates, f"{validation_year - config.lgbols_lookback_years:04d}-01-01")
    offset = sum(groups[:first])
    valid_features, valid_targets, _, valid_groups = validation
    if offset >= len(targets):
        raise ValueError("No training factors in the requested lookback.")
    return fit_lgbols(
        features[offset:], targets[offset:], config,
        validation_factors=valid_features, validation_targets=valid_targets,
        groups=groups[first:], validation_groups=valid_groups,
    )
