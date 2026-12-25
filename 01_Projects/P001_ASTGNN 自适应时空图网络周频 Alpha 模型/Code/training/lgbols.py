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


#每个交易日独立排序，当前尝试一日内分5档和10档，对比效果
def relevance_labels(targets, groups, bins=5):
    if not groups or any(size <= 0 for size in groups) or sum(groups) != len(targets):
        raise ValueError("Ranking groups must cover all labeled rows.")
    labels = np.empty(len(targets), dtype=np.int32)
    start = 0
    for size in groups:
        end = start + size
        values = targets[start:end]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite ranking labels.")
        #去重，相同数值的放在平均排名
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        midpoint = counts.cumsum() - (counts + 1) / 2
        labels[start:end] = (bins * midpoint / size).astype(np.int32)[inverse]
        start = end
    return labels

#模型训练与验证，核心代码，支持MSE，Heber和LambdaRank
#
def fit_lgbols(factors, targets, config, *, validation_factors, validation_targets,
               groups=None, validation_groups=None):
    lightgbm = require_lightgbm()
    objective = config.lgbols_objective
    ranking = objective == "lambdarank"
    metric = {"lambdarank": "ndcg", "huber": "huber"}.get(objective, "l2")
    # 将数据转换为 NumPy
    labels, valid_labels = targets.numpy(), validation_targets.numpy()
    options = {}
    if minimum := getattr(config, "lgbols_min_data_in_leaf", 0):
        options["min_data_in_leaf"] = minimum #LightGBM 的叶节点最小样本数
    #处理 LambdaRank 的特殊参数
    cutoff = getattr(config, "lgbols_ndcg_at", 50)
    if ranking:#训练标签转换为分级
        bins = config.lgbols_relevance_bins
        labels = relevance_labels(labels, groups, bins)
        valid_labels = relevance_labels(valid_labels, validation_groups, bins)
        options["eval_at"] = [cutoff]
        options["lambdarank_truncation_level"] = cutoff + 3
    #构建数据集
    dataset = lightgbm.Dataset(factors.numpy(), label=labels, group=groups if ranking else None)
    validation = lightgbm.Dataset(
        validation_factors.numpy(), label=valid_labels, reference=dataset,
        group=validation_groups if ranking else None,
    )
    evaluations = {}
    booster = lightgbm.train(
        {
            "boosting_type": config.lgbols_boosting_type,
            "objective": objective,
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
    #选择最佳迭代轮数
    metric = f"ndcg@{cutoff}" if ranking else metric
    losses = evaluations["validation"][metric]
    if not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError(f"Non-finite LightGBM validation {metric}.")
    best_index = (max if ranking else min)(range(len(losses)), key=losses.__getitem__)
    return booster, best_index + 1, metric, losses[best_index]

#选取调整历史弱因子
def fit_factor_blocks(training, validation, validation_year, config, *, first_T=None):
    features, targets, dates, groups = training
    # 旧因子包按决策年回看。新因子包提供按开仓年推算出的首个 T。
    if first_T is None:
        first_T = f"{validation_year - config.lgbols_lookback_years:04d}-01-01"
    first = bisect_left(dates, first_T)
    offset = sum(groups[:first])
    valid_features, valid_targets, _, valid_groups = validation
    if offset >= len(targets):
        raise ValueError("No training factors in the requested lookback.")
    return fit_lgbols(
        features[offset:], targets[offset:], config,
        validation_factors=valid_features, validation_targets=valid_targets,
        groups=groups[first:], validation_groups=valid_groups,
    )
