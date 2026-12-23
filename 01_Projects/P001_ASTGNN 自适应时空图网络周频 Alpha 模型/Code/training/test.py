import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import torch

from training.run_config import TrainingConfig
from dataset.day import DayPanel
from training.daily_samples import open_daily_samples
from training.lgbols import require_lightgbm
from training.run_config import input_fingerprints, parse_run, write_run_snapshot
from training.train import (
    PREDICTION_KEYS,
    add_industry_prior_arguments, annual_scores, industry_prior_options, log_training_plan, resolve_device,
)
from utils.logger import report, single_seed_logs, stage


# 固定一个预测年度训练并输出分数，不遍历其他年度。
def main():
    parser = argparse.ArgumentParser(
        description="Train ASTGNN for one fixed day-data prediction year."
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Daily dataset directory or legacy day panel.",
    )
    parser.add_argument("--split-plan", type=Path, help="Offline rolling split JSON for the daily dataset.")
    parser.add_argument("--prediction-year", type=int, required=True)
    parser.add_argument(
        "--train-start-year",
        type=int,
        help="Optional explicit first training calendar year; must match training_years.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output CSV for this prediction year"
    )
    defaults = TrainingConfig()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(defaults.checkpoint_dir))
    parser.add_argument("--resume", action="store_true", help="Resume the model from its epoch checkpoint.")
    parser.add_argument("--log-file", type=Path, help="Optional UTF-8 run log path.")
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
    add_industry_prior_arguments(parser, defaults)
    args, defaults = parse_run(parser, defaults)
    experiment = args.experiment_name or args.output.stem
    with single_seed_logs(experiment, defaults.random_seed, args.output, args.log_file) as (main_logger, logger):
        run_fixed_year(args, defaults, parser, main_logger, logger)


def run_fixed_year(args, defaults, parser, main_logger, logger):
    run_started = perf_counter()
    industry_prior_options(parser, args)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if defaults.checkpoint_every_epochs < 1:
        parser.error("config.checkpoint_every_epochs must be positive")
    if defaults.checkpoint_every_training_days < 1:
        parser.error("config.checkpoint_every_training_days must be positive")
    if (
        not 1 <= args.lgbols_lookback_years <= defaults.training_years
        or args.lgbols_num_boost_round < 1
    ):
        parser.error("lgbols lookback must be within the training period and boost rounds positive")

    stage(1, 6, "Loading prepared data...", logger)
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    train_start_year = (
        args.train_start_year
        if args.train_start_year is not None
        else args.prediction_year - defaults.training_years - 1
    )
    if args.prediction_year - train_start_year != defaults.training_years + 1:
        parser.error(
            "--prediction-year minus --train-start-year must equal "
            "config.training_years plus one validation year"
        )
    panel = open_daily_samples(args.data, args.split_plan, defaults)
    if panel is not None:
        years = panel.select_years(args.prediction_year, args.prediction_year)
        inputs = panel.fingerprints(years)
    else:
        inputs = input_fingerprints(args.data)
        panel = DayPanel(args.data, logger=logger)
        panel.validate_target_offsets(defaults.target_start_offset, defaults.target_end_offset)
        available = {current_date.year for current_date in panel.dates}
        if args.prediction_year not in available:
            parser.error("--prediction-year has no observations in the input data")
        if args.prediction_year - 1 not in available:
            parser.error("The validation year immediately before --prediction-year has no observations.")
        if panel.dates[0].year > train_start_year:
            parser.error(
                f"Input data begins in {panel.dates[0].year}, after requested training start "
                f"year {train_start_year}."
            )

    require_lightgbm()
    report(
        f"Training from {train_start_year}, validating {args.prediction_year - 1}, "
        f"and predicting {args.prediction_year}; "
        "this may take some time.",
        logger,
    )
    config = defaults
    device = resolve_device(config.device, logger)
    snapshot = args.output.with_suffix(args.output.suffix + ".resolved_config.json")
    write_run_snapshot(
        snapshot, args, config, inputs,
        device=str(device), train_start_year=train_start_year,
        cpu_threads_per_worker=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads(),
    )
    log_training_plan(main_logger, args, config, args.prediction_year, args.prediction_year,
                      [config.random_seed], [str(device)], snapshot, panel)
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow((*PREDICTION_KEYS, "C"))
        score_count = 0
        for row in annual_scores(
            panel,
            args.prediction_year,
            config,
            device,
            args.checkpoint_dir / f"astgnn_{args.prediction_year}.pt",
            args.resume,
            logger,
            industry_prior_dir=args.industry_prior_dir,
            lambda_gp=args.lambda_gp,
            inputs=inputs,
        ):
            writer.writerow(row)
            score_count += 1
    os.replace(temporary_output, args.output)
    main_logger.info("Published %s, completed groups=%d/1, valid_scores=%d",
                     args.output, int(score_count > 0), score_count)
    report(f"Prediction-year scores written to {args.output}", logger)
    report(f"Fixed-year test completed in {perf_counter() - run_started:.1f}s.", logger)


if __name__ == "__main__":
    main()
