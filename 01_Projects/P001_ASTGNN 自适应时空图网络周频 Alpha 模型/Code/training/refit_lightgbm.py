"""Fit another LightGBM model to a frozen annual ASTGNN factor export."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from training.lgbols import fit_factor_blocks
from training.run_config import TrainingConfig, parse_run, write_run_snapshot

PREDICTION_KEYS = ("date", "stock_id", "validation_year", "prediction_year")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--factor-file", type=Path)
    source, _ = selector.parse_known_args()
    if source.factor_file is None:
        parser.parse_args()
    bundle = torch.load(source.factor_file, map_location="cpu", weights_only=True)
    if bundle["version"] != 1:
        parser.error("Unsupported factor export format.")
    defaults = replace(TrainingConfig(**bundle["model"]), lgbols_enabled=True)
    args, config = parse_run(parser, defaults, model_prefix="lgbols_")
    if not config.lgbols_enabled:
        parser.error("LightGBM refitting requires lightgbm.enabled to be true.")
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error("--output must be a new CSV file.")
    if config.lgbols_lookback_years > bundle["lookback_years"]:
        parser.error("Factor export does not cover the requested lookback.")
    if not bundle["prediction"]:
        parser.error("Factor export contains no prediction rows.")
    booster, iteration, metric, value = fit_factor_blocks(
        bundle["training"], bundle["validation"], bundle["validation_year"], config,
        first_T=bundle.get("factor_first_T", {}).get(str(config.lgbols_lookback_years)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((*PREDICTION_KEYS, "C"))
            for day, stocks, factors in bundle["prediction"]:
                scores = booster.predict(factors.numpy(), num_iteration=iteration,
                                         num_threads=config.lgbols_num_threads)
                if not torch.isfinite(torch.as_tensor(scores)).all():
                    raise ValueError(f"Non-finite prediction scores on {day}.")
                writer.writerows((day, stock, bundle["validation_year"], bundle["year"], score)
                                 for stock, score in zip(stocks, scores))
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    write_run_snapshot(
        args.output.with_suffix(".csv.resolved_config.json"), args, config, bundle["inputs"],
        prediction_year=bundle["year"], metric=metric, metric_value=value,
        best_iteration=iteration,
    )
    print(f"best_iteration={iteration}, validation_{metric}={value:.6g}. {args.output}")


if __name__ == "__main__":
    main()
