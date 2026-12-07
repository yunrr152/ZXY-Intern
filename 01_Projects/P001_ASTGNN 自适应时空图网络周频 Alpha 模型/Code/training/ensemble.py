import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from config import ModelConfig
from dataset.build_day_dataset import build_dataset
from dataset.day import DayPanel
from training.lgbols import require_lightgbm
from training.panel_store import open_panel, write_panel
from training.train import (
    PREDICTION_KEYS,
    add_industry_prior_arguments, annual_scores, configure_logger, industry_prior_options,
    resolve_device,
)

VALIDATED_PREDICTION_SUFFIX = ".lgbm-validated.done"


def mean_predictions(predictions):
    scores = [
        frame.set_index(list(PREDICTION_KEYS), verify_integrity=True)["C"].sort_index()
        for frame in predictions
    ]
    if any(not score.index.equals(scores[0].index) for score in scores[1:]):
        raise ValueError("Prediction keys differ across seeds; cannot average scores.")
    return (sum(scores) / len(scores)).rename("C").reset_index()


def prepare_dataset(args, config):
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=args.resume)
    model_settings = asdict(config)
    # Save effective graph options separately, including any CLI overrides.
    model_settings.pop("industry_prior_dir")
    model_settings.pop("lambda_gp")
    settings = {
        "source_root": str(args.source_root.resolve()),
        "start_date": args.start_date,
        "end_date": args.end_date,
        "first_prediction_year": args.first_prediction_year,
        "last_prediction_year": args.last_prediction_year,
        "validation_years": 1,
        "config": model_settings,
    }
    if args.lambda_gp:
        settings["industry_prior_dir"] = str(args.industry_prior_dir)
        settings["lambda_gp"] = args.lambda_gp
    settings = json.loads(json.dumps(settings))
    manifest = directory / "ensemble_run.json"
    features = directory / "day_features.csv"
    mask = directory / "day_pool_mask.csv"
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        if recorded["settings"].get("validation_years") != 1:
            raise ValueError("Use a new ensemble output directory for the three-way split.")
        if recorded["settings"] != settings:
            raise ValueError("Resume settings differ from the original ensemble run.")
        if any(not path.is_file() or path.stat().st_size != recorded["input_sizes"][path.name]
               for path in (features, mask)):
            raise ValueError("Saved ensemble input CSVs are missing or have changed size.")
        return features, mask, True

    legacy = (directory / "ensemble.log").is_file()
    if legacy:
        raise ValueError("Use a new ensemble output directory for the three-way split.")
    else:
        if (directory / "checkpoints").exists() or any(directory.glob("predict*.parquet")):
            raise ValueError("Cannot establish which data produced the existing ensemble results.")
        with TemporaryDirectory(prefix="dataset-", dir=directory) as temporary:
            args.features_output = Path(temporary) / features.name
            args.mask_output = Path(temporary) / mask.name
            build_dataset(args)
            args.features_output.replace(features)
            args.mask_output.replace(mask)

    temporary_manifest = manifest.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps({
        "settings": settings,
        "input_sizes": {path.name: path.stat().st_size for path in (features, mask)},
    }, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest)
    return features, mask, False


def write_parquet(frame, path):
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, engine="pyarrow", index=False)
    temporary.replace(path)


def load_panel(args, config, features, mask, logger):
    panel = DayPanel(features, mask, logger)
    if (
        args.first_prediction_year < panel.dates[0].year + config.training_years + 1
        or args.last_prediction_year > panel.dates[-1].year
    ):
        raise ValueError("Prediction years must be covered by the panel and its training history.")
    return panel


def train_seed(args, config, index, features, mask, panel=None):
    seed = config.random_seed
    logger = configure_logger(args.output_dir / f"seed_{seed}.log")
    device = resolve_device(config.device, logger)
    if panel is None:
        panel = load_panel(args, config, features, mask, logger)
    checkpoint_dir = args.output_dir / "checkpoints" / f"seed_{seed}"
    parquet_path = args.output_dir / f"predict{index}.parquet"
    csv_path = args.output_dir / f"predict{index}.csv.tmp"
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow((*PREDICTION_KEYS, "C"))
        for year in range(args.first_prediction_year, args.last_prediction_year + 1):
            writer.writerows(annual_scores(
                panel, year, config, device, checkpoint_dir / f"astgnn_{year}.pt",
                resume=args.resume, logger=logger,
                industry_prior_dir=args.industry_prior_dir, lambda_gp=args.lambda_gp,
            ))
    frame = pd.read_csv(csv_path, dtype={"stock_id": "string"}, parse_dates=["date"])
    if frame.empty:
        raise ValueError(f"Seed {seed} produced no predictions.")
    write_parquet(frame, parquet_path)
    parquet_path.with_suffix(VALIDATED_PREDICTION_SUFFIX).touch()
    csv_path.unlink()


def configure_worker_threads(cpu_threads):
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)


def train_mapped_seed(job, panel_path):
    train_seed(*job, panel=open_panel(panel_path))


def main():
    defaults = ModelConfig()
    parser = argparse.ArgumentParser(description="Build daily data and train a three-seed ensemble.")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--start-date", type=int, required=True, help="Inclusive YYYYMMDD.")
    parser.add_argument("--end-date", type=int, required=True, help="Inclusive YYYYMMDD.")
    parser.add_argument("--first-prediction-year", type=int, required=True)
    parser.add_argument("--last-prediction-year", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume using the original run directory.")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--workers", type=int, default=len(defaults.ensemble_seeds),
                        help="Number of seed processes; use 1 for sequential training.")
    parser.add_argument("--cpu-threads-per-worker", type=int,
                        help="PyTorch CPU threads per seed process. Parallel runs default to "
                             "available logical CPUs divided by workers, capped at four.")
    parser.add_argument("--seed-devices", nargs="+",
                        help="Optional device for each seed, in configured seed order.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    add_industry_prior_arguments(parser, defaults)
    args = parser.parse_args()
    industry_prior_options(parser, args)
    if args.epochs < 1 or args.first_prediction_year > args.last_prediction_year:
        parser.error("Epochs must be positive and the prediction-year range must be ordered.")
    seeds = defaults.ensemble_seeds
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("ensemble_seeds must contain at least one seed and no duplicates.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.cpu_threads_per_worker is not None and args.cpu_threads_per_worker < 1:
        parser.error("--cpu-threads-per-worker must be positive.")
    if args.seed_devices is not None and len(args.seed_devices) != len(seeds):
        parser.error("--seed-devices requires one device per configured seed.")

    import pyarrow

    require_lightgbm()
    devices = args.seed_devices or [args.device] * len(seeds)
    for device_name in dict.fromkeys(devices):
        resolve_device(device_name)
    run_config = replace(defaults, use_resnet=False, epochs=args.epochs, device=args.device)
    features, mask, reuse_predictions = prepare_dataset(args, run_config)
    pending = []
    prediction_paths = []
    for index, (seed, device_name) in enumerate(zip(seeds, devices), start=1):
        parquet_path = args.output_dir / f"predict{index}.parquet"
        prediction_paths.append(parquet_path)
        if (
            reuse_predictions
            and parquet_path.with_suffix(VALIDATED_PREDICTION_SUFFIX).is_file()
            and parquet_path.is_file()
        ):
            print(f"Reusing completed predictions for seed {seed}.")
            continue
        config = replace(run_config, random_seed=seed, device=device_name)
        pending.append((args, config, index, features, mask))

    worker_count = min(args.workers, len(pending))
    if worker_count == 1:
        if args.cpu_threads_per_worker is not None:
            torch.set_num_threads(args.cpu_threads_per_worker)
        logger = configure_logger(args.output_dir / "ensemble.log")
        panel = load_panel(args, run_config, features, mask, logger)
        for job in pending:
            train_seed(*job, panel=panel)
    elif worker_count > 1:
        cpu_count = (getattr(os, "process_cpu_count", os.cpu_count)() or 1)
        cpu_threads = args.cpu_threads_per_worker or max(1, min(4, cpu_count // worker_count))
        print(f"Training {len(pending)} seeds with {worker_count} processes: "
              f"{', '.join(f'{job[1].random_seed} on {job[1].device}' for job in pending)}")
        print(f"Sharing one memory-mapped panel; {cpu_threads} PyTorch CPU threads per worker.")
        logger = configure_logger(args.output_dir / "ensemble.log")
        with TemporaryDirectory(prefix="training-panel-", dir=args.output_dir) as temporary:
            panel_path = Path(temporary) / "panel.pt"
            write_panel(panel_path, load_panel(args, run_config, features, mask, logger))
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=get_context("spawn"),
                initializer=configure_worker_threads,
                initargs=(cpu_threads,),
            ) as pool:
                futures = {
                    pool.submit(train_mapped_seed, job, panel_path): job[1].random_seed
                    for job in pending
                }
                try:
                    for future in as_completed(futures):
                        future.result()
                        print(f"Completed predictions for seed {futures[future]}.")
                finally:
                    for future in futures:
                        future.cancel()

    predictions = [pd.read_parquet(path, engine="pyarrow") for path in prediction_paths]
    write_parquet(mean_predictions(predictions), args.output_dir / "predict.parquet")


if __name__ == "__main__":
    main()
