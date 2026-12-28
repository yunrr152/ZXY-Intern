import argparse
import csv
from datetime import datetime
from itertools import islice
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from tqdm import tqdm

from training.run_config import TrainingConfig
from training.run_config import (
    checkpoint_identity, input_fingerprints, parse_run, verify_checkpoint_identity, write_run_snapshot,
)
from dataset.day import DayPanel
from dataset.industry_relation import SavedIndustryPrior
from dataset.preprocessing import FeaturePreprocessor
from models.astgnn import ASTGNN
from ops.ifgsm import ifgsm, suspend_running_statistics
from training.lgbols import fit_factor_blocks, require_lightgbm
from training.loss import orthogonality_loss, prepare_prediction_loss, prediction_loss
from training import performance as perf
from training.prepared_year import PreparedYear
from training.daily_samples import DailySamples, PreparedSampleYear, open_daily_samples
from training.predict import model_path, prediction_batches, save_annual_model, validate_model_bundle
from training.rolling import date_key, latest_opening_year, rolling_dates, trading_calendar
from utils.experiment_paths import new_result_dir
from utils.logger import dataset_identity, report, single_seed_logs, stage

PREDICTION_KEYS = ("date", "stock_id", "validation_year", "prediction_year")

def log_training_plan(logger, args, config, first_year, last_year, seeds, devices, snapshot, panel=None):
    prefix, period = dataset_identity(args.data)
    logger.info(
        "Input=%s, dataset=%s, period=%s, split_plan=%s, prediction_years=%d–%d, "
        "train_years=%d, validation_years=1, groups=%d, seeds=%s, devices=%s, resume=%s",
        args.data, prefix, period, args.split_plan, first_year, last_year,
        config.training_years, (last_year - first_year + 1) * len(seeds), seeds, devices, args.resume,
    )
    logger.info(
        "ASTGNN epochs=%d, learning_rate=%g, objective=%s, window=%d, coverage=%g, "
        "scorer=%s, effective_config=%s",
        config.epochs, config.learning_rate, config.prediction_objective, config.seq_len,
        config.min_window_coverage, "LightGBM" if config.lgbols_enabled else "ASTGNN", snapshot,
    )
    if config.prediction_objective == "rankic":
        logger.info("Sigmoid RankIC temperature=%g", config.rankic_temperature)
    if config.lambda_adv:
        attack_objective = config.prediction_objective if config.adv_objective == "prediction" else config.adv_objective
        logger.info("I-FGSM objective=%s, adversarial sample loss=%s", attack_objective, config.prediction_objective)
    if config.lgbols_enabled:
        logger.info("LightGBM objective=%s, rounds=%d", config.lgbols_objective, config.lgbols_num_boost_round)
    if isinstance(panel, DailySamples):
        for year in range(first_year, last_year + 1):
            entry = panel.years[year]
            for phase in ("train_dates", "validation_dates", "prediction_dates"):
                dates = entry[phase]
                logger.info("Prediction year %d, %s %s–%s, days=%d", year, phase, dates[0], dates[-1], len(dates))

#行业先验矩阵，暂不考虑
def add_industry_prior_arguments(parser, defaults):
    parser.add_argument("--industry-prior-dir", type=Path, default=defaults.industry_prior_dir,
                        help="Offline industry matrix export.")
    parser.add_argument("--lambda-gp", type=float, default=defaults.lambda_gp,
                        help="Industry graph loss weight.")


def industry_prior_options(parser, args):
    if not math.isfinite(args.lambda_gp) or args.lambda_gp < 0:
        parser.error("--lambda-gp must be finite and nonnegative.")
    if args.lambda_gp > 0:
        if args.industry_prior_dir is None:
            parser.error("--lambda-gp requires --industry-prior-dir.")
        args.industry_prior_dir = args.industry_prior_dir.resolve()
        try:
            SavedIndustryPrior(args.industry_prior_dir)
        except ValueError as error:
            parser.error(str(error))

#设备管理
def resolve_device(device_name, logger=None):
    """Validate the requested compute device before allocating model tensors."""
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. "
                f"PyTorch={torch.__version__}, PyTorch CUDA build={torch.version.cuda}."
            )
        report(f"Using GPU: {torch.cuda.get_device_name(device)}", logger)
    else:
        report(f"Using device: {device}", logger)
    return device

#模型保护与恢复
def save_checkpoint(
    path,
    year,
    completed_epochs,
    in_progress_epoch,
    next_day_offset,
    running_loss,
    steps,
    skipped,
    model,
    optimizer,
    preprocessor,
    active_ids,
    logger,
    gp_settings=None,
    *,
    split_years,
    best_validation,
    identity=None,
):
    """Atomically save the state needed to resume at an epoch or training-day boundary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    statistics = None
    if preprocessor is not None:
        statistics = tuple(value.detach().cpu() for value in preprocessor._statistics)
    torch.save(
        {
            "year": year,
            "identity": identity,
            "split_years": split_years,
            "best_validation": best_validation,
            "completed_epochs": completed_epochs,
            "in_progress_epoch": in_progress_epoch,
            "next_day_offset": next_day_offset,
            "running_loss": running_loss,
            "steps": steps,
            "skipped": skipped,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "preprocessor_statistics": statistics,
            "active_ids": active_ids.cpu(),
            "gp_settings": gp_settings,
        },
        temporary_path,
    )
    os.replace(temporary_path, path)
    if in_progress_epoch is None:
        report(f"{year}: checkpoint saved after epoch {completed_epochs} to {path}.", logger)
    else:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        report(
            f"{year}: heartbeat {timestamp}; epoch {in_progress_epoch}, "
            f"next training-day offset {next_day_offset}, checkpoint saved to {path}.",
            logger,
        )

#恢复函数
@perf.timed("checkpoint_restore")
def restore_checkpoint(path, year, model, optimizer, preprocessor, active_ids, logger,
                       gp_settings=None, *, split_years, identity=None):
    """Restore a same-year checkpoint and verify that its stock-node universe matches."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("split_years") != split_years:
        raise ValueError("Checkpoint uses a different training/validation/prediction split.")
    if checkpoint.get("gp_settings") != gp_settings:
        raise ValueError("Checkpoint industry prior or graph loss weight differs from this run.")
    if checkpoint.get("year") != year:
        raise ValueError(f"Checkpoint {path} belongs to year {checkpoint.get('year')}, not {year}.")
    if not torch.equal(checkpoint["active_ids"].cpu(), active_ids.cpu()):
        raise ValueError("Checkpoint stock-node universe differs from the current training data.")
    if identity is not None or checkpoint.get("identity") is not None:
        verify_checkpoint_identity(checkpoint.get("identity"), identity)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if preprocessor is not None:
        preprocessor._statistics = tuple(checkpoint["preprocessor_statistics"])
    # Support checkpoints saved before intra-epoch heartbeat support was added.
    completed_epochs = int(checkpoint.get("completed_epochs", checkpoint.get("epoch_completed", 0)))
    state = {
        "completed_epochs": completed_epochs,
        "in_progress_epoch": checkpoint.get("in_progress_epoch"),
        "next_day_offset": int(checkpoint.get("next_day_offset", 0)),
        "running_loss": float(checkpoint.get("running_loss", 0.0)),
        "steps": int(checkpoint.get("steps", 0)),
        "skipped": int(checkpoint.get("skipped", 0)),
        "best_validation": checkpoint["best_validation"],
    }
    if state["in_progress_epoch"] is None:
        report(f"{year}: resumed checkpoint after epoch {completed_epochs} from {path}.", logger)
    else:
        report(
            f"{year}: resumed epoch {state['in_progress_epoch']} from training-day offset "
            f"{state['next_day_offset']} using {path}.",
            logger,
        )
    return state


def usable_labels(target, valid, objective):
    if objective == "mse":
        return bool(valid.any())
    # 单标签或恒定标签无法定义截面相关系数。
    labels = target[valid]
    return labels.numel() >= 2 and bool(labels.max() > labels.min())


# 以同一个模型计算干净样本、正交惩罚和对抗样本损失。
def training_loss(model, x, stock_ids, target, valid, config, *, industry_prior=None, lambda_gp=0.0):
    clean = perf.trace_forward("clean_forward", model, x, stock_ids, industry_prior=industry_prior)
    with perf.span("clean_loss", "module", gpu=True), perf.trace_range("clean_loss"):
        criterion = prepare_prediction_loss(
            target, valid, config.prediction_objective, config.rankic_temperature,
        )
        loss = criterion(clean["C"])
        loss = loss + config.lambda_orth * orthogonality_loss(clean["Z"]) #加入正交损失
        if industry_prior is not None: #行业图损失
            loss = loss + lambda_gp * clean["L_GP"]
    if config.lambda_adv: #对抗损失，不考虑正交损失和图损失
        attack_criterion = criterion
        if config.adv_objective != "prediction" and config.adv_objective != config.prediction_objective:
            attack_criterion = prepare_prediction_loss(target, valid, config.adv_objective)

        def attack_objective(inputs): #专指attack_criterion下规定的更新损失函数
            return attack_criterion(model(inputs, stock_ids)["C"])

        #对抗样本的统计参数不会更新统计量
        with suspend_running_statistics(model):
            with perf.span("IFGSM", "module", gpu=True), perf.trace_range("IFGSM"):
                adversarial = ifgsm(
                    x, attack_objective, config.adv_epsilon, config.adv_step_size, config.adv_steps
                )
            with perf.span("adversarial_forward_loss", "module", gpu=True), perf.trace_range("adversarial_forward_loss"):
                adversarial_scores = model(adversarial, stock_ids)["C"]
                loss = loss + config.lambda_adv * criterion(adversarial_scores)
    return loss


@torch.no_grad()
@perf.timed("validation_prediction")
def validation_prediction_loss(model, panel, prepared, days, device):
    model.eval()
    losses = []
    for day in days:
        mapped_ids, target, valid = prepared.labels(day)
        if not usable_labels(target, valid, prepared.config.prediction_objective):
            continue
        x = prepared.window(day, prepared.pool_rows(day)).to(device)
        scores = model(x, mapped_ids.to(device))["C"]
        losses.append(prediction_loss(
            scores, target.to(device), valid.to(device), prepared.config.prediction_objective,
            prepared.config.rankic_temperature,
        ))
    if not losses:
        raise ValueError("No usable labeled cross-sections in the validation year.")
    loss = torch.stack(losses).mean().item()
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite validation prediction loss.")
    return loss


@torch.no_grad()
@perf.timed("factor_extraction")
def extract_labeled_factors(model, panel, prepared, days, device, description):
    feature_batches, label_batches, dates = [], [], []
    for day in tqdm(days, desc=description, unit="day",
                    leave=False, disable=None, dynamic_ncols=True, mininterval=1.0):
        mapped_ids, target, valid = prepared.labels(day)
        if not valid.any():
            continue
        x = prepared.window(day, prepared.pool_rows(day)).to(device)
        factors = model(x, mapped_ids.to(device))["Z"].cpu()
        feature_batches.append(factors[valid])
        label_batches.append(target[valid])
        dates.append(panel.dates[day].isoformat())
    if not label_batches:
        raise ValueError(f"No labeled LightGBM samples for {description}.")
    return torch.cat(feature_batches), torch.cat(label_batches), dates, [len(batch) for batch in label_batches]


# 单轮滚动训练，使用验证年选模，再逐日输出预测年的分数。
def annual_scores(panel, year, config, device, checkpoint_path, resume, logger=None, *,
                  industry_prior_dir=None, lambda_gp=None, max_days=None, max_epoch=1, inputs=None,
                  factor_path=None, export_lookback_years=None, model_output=None):
    relative_to_end = config.window_normalization == "relative_to_end"
    identity = (
        checkpoint_identity(config, inputs)
        if inputs is not None or relative_to_end or not config.lgbols_enabled else None
    )
    perf.epoch(year, 0, 0)
    year_started = perf_counter()
    if lambda_gp is None:
        lambda_gp = config.lambda_gp
    if industry_prior_dir is None:
        industry_prior_dir = config.industry_prior_dir
    with perf.span("industry_prior_init"):
        prior_reader = SavedIndustryPrior(industry_prior_dir) if lambda_gp else None
    gp_settings = (str(prior_reader.directory.resolve()), lambda_gp) if prior_reader else None
    #起始日期
    validation_year = year - 1
    first_training_year = validation_year - config.training_years
    split_years = (first_training_year, validation_year - 1, validation_year, year)
    offline = isinstance(panel, DailySamples)
    factor_lookback = export_lookback_years or (config.lgbols_lookback_years if config.lgbols_enabled else 1)
    if offline:
        split = panel.split(year, factor_lookback, config)
        factor_days = split["factor_dates"]
    else:
        available_dates = [date_key(T) for T in panel.dates]
        calendar = trading_calendar(available_dates, config.target_start_offset)
        split = rolling_dates(
            available_dates, calendar, year, config.training_years, config.seq_len,
            config.target_start_offset, config.target_end_offset,
        )
        day_index = {T: index for index, T in enumerate(available_dates)}
        for key in ("train_dates", "validation_dates", "prediction_dates", "fit_dates"):
            split[key] = [day_index[T] for T in split[key]]
        factor_days = split["train_dates"][split["factor_start"][str(factor_lookback)]:]
        split["factor_first_T"] = {
            lookback: panel.dates[day_index[T]].isoformat() for lookback, T in split["factor_first_T"].items()
        }
    training_days = split["train_dates"]
    validation_days = split["validation_dates"]
    prediction_days = split["prediction_dates"]
    factor_first_T = split["factor_first_T"]
    if not validation_days:
        raise ValueError(f"{validation_year}: insufficient trading days for validation labels.")
    report(
        f"Training {first_training_year}–{validation_year - 1}, validating {validation_year}, "
        f"predicting {year}.", logger,
    )
    if logger is not None:
        for phase, days in (("train", training_days), ("validation", validation_days), ("prediction", prediction_days)):
            if days:
                logger.info("%s %d %s: %s to %s, %d trading days",
                            year, config.random_seed, phase, panel.dates[days[0]], panel.dates[days[-1]], len(days))
        for phase in ("train", "validation"):
            logger.info("%s %s purged T: %s", year, phase, split[f"{phase}_purge_dates"])

    stage(2, 6, f"{year}: Loading training inputs and preprocessing statistics...", logger)
    if offline:
        preprocessor = split["preprocessor"]
        active_ids = split["active_ids"]
    else:
        preprocessor = None
        if not relative_to_end:
            preprocessing_started = perf_counter()
            with perf.span("preprocessor_fit"):
                training_pool_features = [panel.pool_features(day) for day in split["fit_dates"]]
                training_pool_features = [features for features in training_pool_features if features.numel()]
                if not training_pool_features:
                    raise ValueError(f"No in-pool observations before validation year {validation_year}.")
                preprocessor = FeaturePreprocessor(config.winsorize_mad_multiplier).fit(torch.cat(training_pool_features))
                del training_pool_features
            report(f"{year}: preprocessing statistics fitted in {perf_counter() - preprocessing_started:.1f}s.", logger)

        active_pool_rows = [ids for day in split["fit_dates"] if (ids := panel.pool_rows(day)).numel()]
        if not active_pool_rows:
            raise ValueError(f"No in-pool stocks before validation year {validation_year}.")
        active_ids = torch.unique(torch.cat(active_pool_rows))
    unknown = active_ids.numel() #unknown是训练中出现的有效节点数
    id_map = torch.full((len(panel.stocks),), unknown, dtype=torch.long)
    id_map[active_ids] = torch.arange(unknown)

    #初始化ADTGNN
    torch.manual_seed(config.random_seed)
    model = ASTGNN(unknown + 1, config).to(device) #未知股票节点映射到unknown+1
    with torch.no_grad():
        model.tgc.M[unknown].zero_() #未知股票节点的初始嵌入设为全零
    #AdamW优化器，权重衰减+梯度更新
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps,
        amsgrad=config.adam_amsgrad,
    )
    resume_state = { #断点机制
        "completed_epochs": 0,
        "in_progress_epoch": None,
        "next_day_offset": 0,
        "running_loss": 0.0,
        "steps": 0,
        "skipped": 0,
        "best_validation": None,
    }

    #只有又开resume并且checkpoint保存目录不变的情况下，换数据会产生信息错位
    if resume and checkpoint_path.is_file():
        resume_state = restore_checkpoint(
            checkpoint_path, year, model, optimizer, preprocessor, active_ids, logger,
            gp_settings, split_years=split_years, identity=identity,
        )
        if resume_state["completed_epochs"] > config.epochs:
            raise ValueError(
                f"Checkpoint completed {resume_state['completed_epochs']} epochs, exceeding configured "
                f"epochs={config.epochs}."
            )
    elif resume and logger is not None:
        logger.warning("No checkpoint at %s for %d, starting at epoch 1.", checkpoint_path, year)
    if prior_reader is not None and training_days and resume_state["completed_epochs"] < config.epochs:
        first_day = panel.dates[training_days[0]]
        last_day = panel.dates[training_days[-1]]
        if prior_reader.snapshots is not None and (
            first_day < prior_reader.start or last_day > prior_reader.end
        ):
            raise ValueError(
                f"{year}: industry prior covers {prior_reader.start} through {prior_reader.end}, "
                f"but training needs {first_day} through {last_day}."
            )
        report(
            f"{year}: industry prior enabled (lambda_gp={lambda_gp:g}) "
            f"from {prior_reader.directory} for {first_day} through {last_day}.",
            logger,
        )
    stage(3, 6, f"{year}: Training ASTGNN...", logger)
    with perf.span("prepared_year_init"):
        if offline:
            prepared = PreparedSampleYear(panel, preprocessor, id_map, config, prediction_days)
        else:
            prepared = PreparedYear(panel, preprocessor, id_map, config)
    best_validation = resume_state["best_validation"]

    #epoh：每个交易日进行独立参数更新，整个训练区间遍历完之后为一个epoh
    for epoch in range(resume_state["completed_epochs"], config.epochs):
        epoch_started = perf_counter()
        model.train()
        #恢复当前epoh的训练状态
        resume_epoch = resume_state["in_progress_epoch"] == epoch + 1
        start_offset = resume_state["next_day_offset"] if resume_epoch else 0
        steps = resume_state["steps"] if resume_epoch else 0
        skipped = resume_state["skipped"] if resume_epoch else 0
        total_loss = resume_state["running_loss"] if resume_epoch else 0.0
        perf.epoch(year, epoch + 1, start_offset)
        days_to_run = training_days[start_offset:]
        if max_days is not None and epoch + 1 == max_epoch and max_days > len(days_to_run):
            raise ValueError("The requested short run exceeds the number of training days.")
        loop_started = perf_counter()
        with perf.span("training_loop", "epoch"):
            with tqdm(
                days_to_run,
                desc=f"{year} epoch {epoch + 1}/{config.epochs}",
                unit="day",
                leave=False,
                disable=None,
                dynamic_ncols=True,
                mininterval=1.0,
                total=len(training_days),
                initial=start_offset,
            ) as progress:
                #按交易日训练
                for day_offset, day in enumerate(progress, start=start_offset):
                    with perf.step(day_offset, device, trading_date=panel.dates[day]):
                        with perf.span("sample_labels", "module", gpu=False), perf.trace_range("sample_labels"):
                            ids = prepared.pool_rows(day)
                            perf.stock_count(ids.numel())
                            mapped_ids, target, valid = prepared.labels(day)

                        #模型不会在股票数量过少或完全没有有效监督标签的日期进行训练。
                        with perf.span("eligibility", "module"), perf.trace_range("eligibility"):
                            eligible = ids.numel() >= config.min_stocks_per_cross_section and usable_labels(
                                target, valid, config.prediction_objective,
                            )
                        if not eligible:
                            skipped += 1
                        else:#构建输入特征
                            with perf.span("sample_window", "module"), perf.trace_range("sample_window"):
                                window = prepared.window(day, ids)
                            with perf.span("host_to_device", "module", gpu=True), perf.trace_range("host_to_device"):
                                x = window.to(device)
                            del window
                            with perf.span("zero_grad", "module", gpu=False), perf.trace_range("zero_grad"):
                                optimizer.zero_grad(set_to_none=True)
                            industry_prior = None
                            if prior_reader is not None:
                                with perf.span("industry_prior_prepare", "module", gpu=False), perf.trace_range("industry_prior_prepare"):
                                    stock_codes = [panel.stocks[i] for i in ids.tolist()]
                                    industry_prior = prior_reader.for_day(panel.dates[day], stock_codes)
                            #损失函数
                            with perf.span("labels_to_device", "module", gpu=True), perf.trace_range("labels_to_device"):
                                device_labels = mapped_ids.to(device), target.to(device), valid.to(device)
                            loss = training_loss(
                                model, x, *device_labels, config,
                                industry_prior=industry_prior, lambda_gp=lambda_gp,
                            )
                            del device_labels
                            #反向传播和梯度更新
                            with perf.span("finite_check", "module", gpu=True), perf.trace_range("finite_check"):
                                if not torch.isfinite(loss):
                                    raise RuntimeError(f"Non-finite training loss on {panel.dates[day]}")
                            with perf.span("backward", "module", gpu=True), perf.trace_range("backward"):
                                loss.backward()
                            with perf.span("optimizer", "module", gpu=True), perf.trace_range("optimizer"):
                                optimizer.step()
                            with perf.span("loss_item", "module", gpu=True), perf.trace_range("loss_item"):
                                total_loss += loss.detach().item()
                            steps += 1
                            perf.mark_update()
                        with perf.span("progress_metrics", "module", gpu=False), perf.trace_range("progress_metrics"):
                            if steps:
                                progress.set_postfix(
                                    loss=f"{total_loss / steps:.5g}", usable=steps, skipped=skipped,
                                    refresh=False,
                                )
                        #定期保存checkpoint
                        next_day_offset = day_offset + 1
                        if (
                            next_day_offset % config.checkpoint_every_training_days == 0
                            and next_day_offset < len(training_days)
                        ):
                            with perf.span("checkpoint_save_in_loop"), perf.trace_range("checkpoint_save_in_loop"):
                                save_checkpoint(
                                    checkpoint_path,
                                    year,
                                    epoch,
                                    epoch + 1,
                                    next_day_offset,
                                    total_loss,
                                    steps,
                                    skipped,
                                    model,
                                    optimizer,
                                    preprocessor,
                                    active_ids,
                                    logger,
                                    gp_settings,
                                    split_years=split_years,
                                    best_validation=best_validation,
                                    identity=identity,
                                )
                    if max_days is not None and epoch + 1 == max_epoch and next_day_offset >= max_days:
                        elapsed = perf_counter() - loop_started
                        report(
                            f"Short run: epoch={epoch + 1}, days={next_day_offset}, "
                            f"updates={steps}, training_loop_seconds={elapsed:.6f}", logger,
                        )
                        raise perf.BenchmarkComplete

        if not steps:
            raise ValueError(f"No usable training cross-sections for prediction year {year}.")
        validation_loss = validation_prediction_loss(model, panel, prepared, validation_days, device)
        with perf.span("best_model_snapshot"):
            improved = best_validation is None or validation_loss < best_validation["loss"]
            if improved:
                best_validation = {
                    "epoch": epoch + 1,
                    "loss": validation_loss,
                    "model_state": {
                        name: value.detach().to("cpu", copy=True)
                        for name, value in model.state_dict().items()
                    },
                }
        report(
            f"{year} epoch {epoch + 1}/{config.epochs}: loss={total_loss / steps:.6g}, "
            f"validation_loss={validation_loss:.6g}, usable_days={steps}, skipped_days={skipped}, "
            f"best_epoch={best_validation['epoch']}, new_best={improved}, "
            f"time={perf_counter() - epoch_started:.1f}s",
            logger,
        )
        if (epoch + 1) % config.checkpoint_every_epochs == 0 or epoch + 1 == config.epochs:
            with perf.span("checkpoint_save_epoch_end"):
                save_checkpoint(
                    checkpoint_path,
                    year,
                    epoch + 1,
                    None,
                    0,
                    0.0,
                    0,
                    0,
                    model,
                    optimizer,
                    preprocessor,
                    active_ids,
                    logger,
                    gp_settings,
                    split_years=split_years,
                    best_validation=best_validation,
                    identity=identity,
                )

    perf.epoch(year, 0, 0)
    with perf.span("best_model_restore"):
        model.load_state_dict(best_validation["model_state"])
    report(
        f"{year}: ASTGNN epoch budget {config.epochs} reached; "
        f"loaded best epoch {best_validation['epoch']} (validation loss {best_validation['loss']:.6g}).", logger,
    )
    model.eval()
    if config.lgbols_enabled or factor_path is not None:
        factor_started = perf_counter()
        stage(4, 6, f"{year}: Extracting {config.num_factors} factors...", logger)
        training_factors = extract_labeled_factors(
            model, panel, prepared, factor_days, device, f"{year} training factors"
        )
        validation_factors = extract_labeled_factors(
            model, panel, prepared, validation_days, device, f"{validation_year} validation factors"
        )
        report(f"{year}: factor extraction completed in {perf_counter() - factor_started:.1f}s.", logger)

    booster = best_iteration = metric = metric_value = None
    if config.lgbols_enabled:
        factor_matrix, target_vector, _, _ = training_factors
        stage(
            5,
            6,
            f"{year}: Fitting LightGBM GBDT from {len(target_vector):,} extracted training rows, "
            f"{factor_matrix.size(1)} factors, up to {config.lgbols_num_boost_round} rounds; "
            f"objective={config.lgbols_objective}, {len(validation_factors[1]):,} validation samples...",
            logger,
        )
        lightgbm_started = perf_counter()
        with perf.span("lightgbm_fit_validation"):
            booster, best_iteration, metric, metric_value = fit_factor_blocks(
                training_factors, validation_factors, validation_year, config,
                first_T=factor_first_T[str(config.lgbols_lookback_years)],
            )
        report(
            f"{year}: LightGBM fitted in {perf_counter() - lightgbm_started:.1f}s; "
            f"best_iteration={best_iteration}, validation_{metric}={metric_value:.6g}.", logger,
        )
    else:
        report(f"{year}: using direct ASTGNN scores.", logger)
    if model_output is not None:
        save_annual_model(
            model_output, config, inputs, year, best_validation, booster, best_iteration,
            metric, metric_value, [panel.stocks[index] for index in active_ids.tolist()], preprocessor,
        )
        report(f"{year}: published prediction model to {model_output}.", logger)
        return

    stage(6, 6, f"{year}: Saving prediction scores...", logger)
    prediction_started = perf_counter()
    factor_batches = []
    predicted_dates = []
    predicted_stocks = set()
    score_count = 0
    for day_text, stocks, factors, scores in prediction_batches(
        panel, prepared, prediction_days, model, booster, best_iteration, config, device, year,
        include_factors=factor_path is not None,
    ):
        predicted_dates.append(day_text)
        predicted_stocks.update(stocks)
        score_count += len(stocks)
        if factor_path is not None:
            factor_batches.append((day_text, stocks, factors))
        for stock, score in zip(stocks, scores.tolist()):
            yield day_text, stock, validation_year, year, score
    if factor_path is not None:
        factor_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=factor_path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            torch.save({
                "version": 1, "year": year, "validation_year": validation_year,
                "seed": config.random_seed, "inputs": inputs,
                "model": checkpoint_identity(config, inputs)["model"],
                "lookback_years": factor_lookback,
                "factor_first_T": factor_first_T,
                "training": training_factors, "validation": validation_factors,
                "prediction": factor_batches,
            }, temporary)
            temporary.replace(factor_path)
        finally:
            temporary.unlink(missing_ok=True)
    with perf.span("annual_cache_release"):
        del prepared
    report(
        f"{year}: prediction completed in {perf_counter() - prediction_started:.1f}s; "
        f"dates={len(predicted_dates)}, range={predicted_dates[:1] + predicted_dates[-1:]}, "
        f"stocks={len(predicted_stocks)}, valid_scores={score_count}; "
        f"total annual time {perf_counter() - year_started:.1f}s.",
        logger,
    )
    return score_count


# 读取命令行参数，按验证年份汇总预测结果。
def fit_model_groups(panel, years, config, device, checkpoint_dir, args, inputs, logger):
    for year in years:
        path = model_path(args.model_dir, year, config.random_seed)
        if path.exists():
            if not args.resume:
                raise FileExistsError(f"Model already exists: {path}")
            validate_model_bundle(path, config, inputs, year)
            report(f"Reusing trained model {path}.", logger)
            continue
        for _ in annual_scores(
            panel, year, config, device, checkpoint_dir / f"astgnn_{year}.pt",
            args.resume, logger, industry_prior_dir=args.industry_prior_dir, lambda_gp=args.lambda_gp,
            inputs=inputs, model_output=path,
        ):
            raise RuntimeError("Model fitting unexpectedly returned prediction scores.")
        if not path.is_file():
            raise RuntimeError(f"Training produced no model for year {year}, seed {config.random_seed}.")
    return len(years)


def write_parquet_scores(path, rows, arrow, parquet):
    schema = arrow.schema([
        ("date", arrow.timestamp("ns")),
        ("stock_id", arrow.string()),
        ("validation_year", arrow.int64()),
        ("prediction_year", arrow.int64()),
        ("C", arrow.float64()),
    ])
    rows = iter(rows)
    with parquet.ParquetWriter(path, schema) as writer:
        while batch := list(islice(rows, 65536)):
            dates, stock_ids, validation_years, prediction_years, scores = zip(*batch)
            with perf.span("prediction_parquet_write"):
                writer.write_table(arrow.Table.from_arrays(
                    [arrow.array(dates, type=arrow.string()).cast(schema.field("date").type),
                     arrow.array(stock_ids, type=arrow.string()),
                     arrow.array(validation_years, type=arrow.int64()),
                     arrow.array(prediction_years, type=arrow.int64()),
                     arrow.array(scores, type=arrow.float64())],
                    schema=schema,
                ))


def parse_training_args(argv=None):
    parser = argparse.ArgumentParser(description="Train ASTGNN on rolling day panels.")
    parser.add_argument("--data", type=Path, required=True, help="Daily dataset directory or legacy day panel.")
    parser.add_argument("--split-plan", type=Path, help="Offline rolling split JSON for the daily dataset.")
    parser.add_argument(
        "--output", type=Path,
        help="Prediction file (.csv or .parquet). Defaults to results/astgnn/<experiment>/<batch>/predict.parquet.",
    )
    defaults = TrainingConfig()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(defaults.checkpoint_dir))
    parser.add_argument("--resume", action="store_true", help="Resume annual models from checkpoints.")
    parser.add_argument("--factor-dir", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Fit and save models for independent prediction.")
    parser.add_argument("--export-lookback-years", type=int)
    parser.add_argument("--log-file", type=Path, help="Optional UTF-8 run log path.")
    parser.add_argument(
        "--first-prediction-year",
        type=int,
        help="Optional first prediction year; defaults to the earliest feasible year.",
    )
    parser.add_argument(
        "--last-prediction-year",
        type=int,
        help="Optional last prediction year; defaults to the latest data year.",
    )
    parser.add_argument(
        "--lgbols-lookback-years",
        type=int,
        default=defaults.lgbols_lookback_years,
    )
    parser.add_argument(
        "--lgbols-num-boost-round",
        type=int,
        default=defaults.lgbols_num_boost_round,
    )
    perf.add_arguments(parser)
    parser.add_argument("--cpu-threads-per-worker", type=int)
    parser.add_argument("--cpu-interop-threads", type=int)
    add_industry_prior_arguments(parser, defaults)
    # A shared model config may also declare the seed list for the ensemble entry point.
    args, defaults = parse_run(parser, defaults, argv=argv, ignored_fields={"runtime.ensemble_seeds"})
    if args.output is None:
        if args.resume:
            parser.error("--resume requires the original --output path.")
        args.experiment_name = args.experiment_name or "astgnn"
        args.output = new_result_dir(args.experiment_name) / "predict.parquet"
    return parser, args, defaults


def main():
    parser, args, defaults = parse_training_args()
    experiment = args.experiment_name or args.output.stem
    print(f"Run directory: {args.output.parent.resolve()}", flush=True)
    with single_seed_logs(experiment, defaults.random_seed, args.output, args.log_file) as (main_logger, logger):
        run_cli_training(args, defaults, parser, main_logger, logger)


def run_cli_training(args, defaults, parser, main_logger, logger):
    run_started = perf_counter()
    perf.validate(parser, args)
    if args.model_dir is not None and (args.split_plan is None or args.factor_dir or args.perf_max_days):
        parser.error("--model-dir requires prepared daily samples and excludes factor export and bounded runs.")
    minimum_export = defaults.lgbols_lookback_years if defaults.lgbols_enabled else 1
    if args.export_lookback_years is not None and (
        args.factor_dir is None
        or not minimum_export <= args.export_lookback_years <= defaults.training_years
    ):
        parser.error("--export-lookback-years requires --factor-dir and must cover the fitted lookback")
    if args.cpu_threads_per_worker is not None and args.cpu_threads_per_worker < 1:
        parser.error("--cpu-threads-per-worker must be positive")
    if args.cpu_interop_threads is not None and args.cpu_interop_threads < 1:
        parser.error("--cpu-interop-threads must be positive")
    output_format = args.output.suffix.lower()
    if output_format not in {".csv", ".parquet"}:
        parser.error("--output must end in .csv or .parquet")
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    if output_format == ".parquet":
        try:
            import pyarrow as arrow
            import pyarrow.parquet as parquet
        except ImportError:
            parser.error("Parquet output requires pyarrow.")
    industry_prior_options(parser, args)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if defaults.checkpoint_every_epochs < 1:
        parser.error("config.checkpoint_every_epochs must be positive")
    if defaults.checkpoint_every_training_days < 1:
        parser.error("config.checkpoint_every_training_days must be positive")
    if defaults.lgbols_enabled and (
        not 1 <= args.lgbols_lookback_years <= defaults.training_years
        or args.lgbols_num_boost_round < 1
    ):
        parser.error("lgbols lookback must be within the training period and boost rounds positive")
    if defaults.lgbols_enabled:
        require_lightgbm()

    if args.cpu_threads_per_worker is not None:
        torch.set_num_threads(args.cpu_threads_per_worker)
    if args.cpu_interop_threads is not None:
        torch.set_num_interop_threads(args.cpu_interop_threads)
    perf.new_session(args)
    completed = False
    with perf.session(args, "single", monitor=True):
        run_training(args, defaults, output_format, run_started, parser, main_logger, logger)
        completed = True
    if not completed:
        main_logger.info("Bounded performance benchmark finished before publishing predictions.")


def run_training(args, defaults, output_format, run_started, parser, main_logger, logger):
    if output_format == ".parquet":
        import pyarrow as arrow
        import pyarrow.parquet as parquet

    stage(1, 6, "Loading prepared data...", logger)
    panel = open_daily_samples(args.data, args.split_plan, defaults)
    if panel is not None:
        years = panel.select_years(args.first_prediction_year, args.last_prediction_year)
        first_year, last_year = years[0], years[-1]
        with perf.span("input_fingerprints"):
            inputs = panel.fingerprints(years)
    else:
        with perf.span("input_fingerprints"):
            inputs = input_fingerprints(args.data)
        with perf.span("parquet_panel_load"):
            panel = DayPanel(args.data, logger=logger)
        panel.validate_target_offsets(defaults.target_start_offset, defaults.target_end_offset)
        earliest_feasible_year = panel.dates[0].year + defaults.training_years + 1
        latest_data_year = latest_opening_year(panel.dates, defaults.target_start_offset)
        if earliest_feasible_year > latest_data_year:
            parser.error(
                f"The dataset needs {defaults.training_years} training calendar years "
                "followed by a validation year and a prediction year."
            )
        first_year = args.first_prediction_year or earliest_feasible_year
        last_year = args.last_prediction_year or latest_data_year
        if first_year < earliest_feasible_year:
            parser.error(
                f"--first-prediction-year must be at least {earliest_feasible_year} for this dataset"
            )
        if last_year > latest_data_year:
            parser.error(f"--last-prediction-year must not exceed {latest_data_year}")
        if first_year > last_year:
            parser.error("--first-prediction-year must not be after --last-prediction-year")
    config = defaults
    perf.effective_config(config)
    device = resolve_device(config.device, logger)
    snapshot = (args.output.parent / "resolved_config.json" if args.model_dir is not None
                else args.output.with_suffix(args.output.suffix + ".resolved_config.json"))
    write_run_snapshot(
        snapshot, args, config, inputs,
        device=str(device), first_prediction_year=first_year, last_prediction_year=last_year,
        cpu_threads_per_worker=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads(),
    )
    log_training_plan(main_logger, args, config, first_year, last_year,
                      [config.random_seed], [str(device)], snapshot, panel)
    if args.model_dir is not None:
        groups = fit_model_groups(panel, range(first_year, last_year + 1), config, device,
                                  args.checkpoint_dir, args, inputs, logger)
        main_logger.info("Published %d model groups in %s.", groups, args.model_dir)
        return

    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    groups_with_scores = []

    def scores():
        for year in range(first_year, last_year + 1):
            checkpoint_path = args.checkpoint_dir / f"astgnn_{year}.pt"
            factor_path = args.factor_dir / f"factors_{year}.pt" if args.factor_dir else None
            if factor_path is not None and factor_path.exists():
                raise FileExistsError(f"Factor output already exists: {factor_path}")
            with perf.span("annual_total_including_output_consumer"):
                count = yield from annual_scores(
                    panel, year, config, device, checkpoint_path, args.resume, logger,
                    industry_prior_dir=args.industry_prior_dir, lambda_gp=args.lambda_gp,
                    max_days=args.perf_max_days, max_epoch=args.perf_max_epoch, inputs=inputs,
                    factor_path=factor_path, export_lookback_years=args.export_lookback_years,
                )
            if count:
                groups_with_scores.append(year)

    with perf.span("rolling_pipeline_and_output"):
        if output_format == ".parquet":
            write_parquet_scores(temporary_output, scores(), arrow, parquet)
        else:
            with temporary_output.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow((*PREDICTION_KEYS, "C"))
                writer.writerows(scores())
        os.replace(temporary_output, args.output)
        report(f"Prediction scores written to {args.output}", logger)
        main_logger.info("Published %s, completed groups=%d/%d, prediction years=%s",
                         args.output, len(groups_with_scores), last_year - first_year + 1, groups_with_scores)
        report(f"Rolling training completed in {perf_counter() - run_started:.1f}s.", logger)


if __name__ == "__main__":
    main()
