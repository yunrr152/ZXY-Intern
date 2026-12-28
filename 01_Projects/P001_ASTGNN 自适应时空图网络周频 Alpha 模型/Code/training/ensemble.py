import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import csv
from dataclasses import asdict, replace
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from training.run_config import TrainingConfig
from dataset.day import DayPanel
from training.daily_samples import open_daily_samples
from training import performance as perf
from training.lgbols import require_lightgbm
from training.panel_store import open_panel, write_panel
from training.rolling import latest_opening_year
from training.run_config import input_fingerprints, parse_run, write_run_snapshot
from training.train import (
    PREDICTION_KEYS,
    add_industry_prior_arguments, annual_scores, fit_model_groups, industry_prior_options,
    log_training_plan, resolve_device,
)
from utils.experiment_paths import new_result_dir
from utils.logger import report, run_log, training_log_dir

VALIDATED_PREDICTION_SUFFIX = ".lgbm-validated.done"


def mean_predictions(predictions):
    scores = [
        frame.set_index(list(PREDICTION_KEYS), verify_integrity=True)["C"].sort_index()
        for frame in predictions
    ]
    if any(not score.index.equals(scores[0].index) for score in scores[1:]):
        raise ValueError("Prediction keys differ across seeds; cannot average scores.")
    return (sum(scores) / len(scores)).rename("C").reset_index()


def record_run_inputs(args, config, devices, inputs):
    directory = args.output_dir
    model_settings = asdict(config)
    if config.adv_objective == "prediction":
        model_settings.pop("adv_objective")
    if config.prediction_objective != "rankic":
        model_settings.pop("rankic_temperature")
    for key, default in (("lgbols_min_data_in_leaf", 0), ("lgbols_ndcg_at", 50),
                         ("window_normalization", "standardized"), ("lgbols_enabled", True)):
        if model_settings[key] == default:
            model_settings.pop(key)
    # Save effective graph options separately, including any CLI overrides.
    model_settings.pop("industry_prior_dir")
    model_settings.pop("lambda_gp")
    model_settings["ensemble_seeds"] = TrainingConfig().ensemble_seeds
    settings = {
        "first_prediction_year": args.first_prediction_year,
        "last_prediction_year": args.last_prediction_year,
        "validation_years": 1,
        "config": model_settings,
    }
    if tuple(args.seeds) != TrainingConfig().ensemble_seeds:
        settings["seeds"] = list(args.seeds)
    if args.lambda_gp:
        settings["industry_prior_dir"] = str(args.industry_prior_dir)
        settings["lambda_gp"] = args.lambda_gp
    data = args.data
    settings["data"] = str(data.resolve())
    if args.split_plan is not None:
        settings["split_plan"] = str(args.split_plan.resolve())
    settings = json.loads(json.dumps(settings))
    manifest = directory / "ensemble_run.json"
    input_sizes = {data.name: data.stat().st_size} if data.is_file() else {}
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        if recorded["settings"].get("validation_years") != 1:
            raise ValueError("Use a new ensemble output directory for the three-way split.")
        if recorded["settings"] != settings:
            raise ValueError("Resume settings differ from the original ensemble run.")
        if recorded.get("input_sizes") != input_sizes:
            raise ValueError("Saved ensemble input size has changed.")
        if recorded.get("inputs_sha256") != inputs:
            raise ValueError("Saved ensemble dataset or split contents have changed.")
        if recorded.get("seed_devices") != devices:
            raise ValueError("Seed devices differ from the original ensemble run.")
        return True

    if (directory / "ensemble.log").is_file():
        raise ValueError("Use a new ensemble output directory for the three-way split.")
    if (
        (directory / "checkpoints").exists()
        or any(directory.glob("predict*.parquet"))
        or any(args.checkpoint_root.glob("seed_*/astgnn_*.pt"))
    ):
        raise ValueError("Cannot establish which data produced the existing ensemble results.")
    temporary_manifest = manifest.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps({
        "settings": settings,
        "inputs_sha256": inputs,
        "seed_devices": devices,
        "input_sizes": input_sizes,
    }, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest)
    return False


def write_parquet(frame, path):
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, engine="pyarrow", index=False)
    temporary.replace(path)


def load_panel(args, config, data, logger):
    daily = open_daily_samples(data, args.split_plan, config)
    if daily is not None:
        return daily
    with perf.span("parquet_panel_load"):
        panel = DayPanel(data, logger=logger)
    panel.validate_target_offsets(config.target_start_offset, config.target_end_offset)
    if (
        args.first_prediction_year < panel.dates[0].year + config.training_years + 1
        or args.last_prediction_year > latest_opening_year(panel.dates, config.target_start_offset)
    ):
        raise ValueError("Prediction years must be covered by the panel and its training history.")
    return panel


def train_seed(args, config, index, data, panel=None):
    seed = config.random_seed
    description = f"experiment={args.experiment_name}, seed={seed}, output={args.output_dir}"
    with run_log(args.log_dir / f"seed_{seed}.log", "training", description) as logger:
        with perf.session(args, f"seed-{seed}", config):
            return run_seed(args, config, index, data, panel, logger)


def run_seed(args, config, index, data, panel, logger):
    if isinstance(panel, Path):
        panel = open_panel(panel)
    seed = config.random_seed
    device = resolve_device(config.device, logger)
    if panel is None:
        panel = load_panel(args, config, data, logger)
    snapshot = args.output_dir / f"seed_{seed}.resolved_config.json"
    write_run_snapshot(
        snapshot, args, config, args.input_fingerprints,
        device=str(device), cpu_threads_per_worker=torch.get_num_threads(),
        cpu_interop_threads=torch.get_num_interop_threads(),
    )
    logger.info("Effective config=%s, resume=%s, device=%s", snapshot, args.resume, device)
    with perf.span("seed_workflow_wall"):
        checkpoint_dir = args.checkpoint_root / f"seed_{seed}"
        if args.model_dir is not None:
            return fit_model_groups(panel, range(args.first_prediction_year, args.last_prediction_year + 1),
                                    config, device, checkpoint_dir, args, args.input_fingerprints, logger)
        parquet_path = args.output_dir / f"predict{index}.parquet"
        csv_path = args.output_dir / f"predict{index}.csv.tmp"
        with csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow((*PREDICTION_KEYS, "C"))
            for year in range(args.first_prediction_year, args.last_prediction_year + 1):
                perf.epoch(year, 0, 0)
                with perf.span("annual_total_including_output_consumer"):
                    writer.writerows(annual_scores(
                        panel, year, config, device, checkpoint_dir / f"astgnn_{year}.pt",
                        resume=args.resume, logger=logger,
                        industry_prior_dir=args.industry_prior_dir, lambda_gp=args.lambda_gp,
                        inputs=args.input_fingerprints,
                    ))
        with perf.span("seed_prediction_materialize"):
            frame = pd.read_csv(csv_path, dtype={"stock_id": "string"}, parse_dates=["date"])
            if frame.empty:
                raise ValueError(f"Seed {seed} produced no predictions.")
            write_parquet(frame, parquet_path)
        parquet_path.with_suffix(VALIDATED_PREDICTION_SUFFIX).touch()
        csv_path.unlink()
        year_count = frame["prediction_year"].nunique()
        logger.info("Published %s, completed groups=%d, valid_scores=%d", parquet_path, year_count, len(frame))
        return year_count


def configure_worker_threads(cpu_threads, interop_threads):
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(interop_threads)


def configure_server_layout(parser, args):
    if not args.server_six_seeds:
        return
    if len(args.seeds) != 6 or len(set(args.seeds)) != 6:
        parser.error("Server mode requires six distinct seeds. Supply --seeds in device order.")
    if args.seed_devices is not None:
        parser.error("Server mode assigns devices automatically. Select physical cards with CUDA_VISIBLE_DEVICES.")
    args.workers = 6
    args.seed_devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3", "cuda:0", "cuda:1"]


def parse_ensemble_args(argv=None):
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description="Train a multi-seed ensemble from prepared daily data.")
    parser.add_argument("--data", type=Path, required=True, help="Daily dataset directory or legacy day panel.")
    parser.add_argument("--split-plan", type=Path, help="Offline rolling split JSON for the daily dataset.")
    parser.add_argument("--first-prediction-year", type=int)
    parser.add_argument("--last-prediction-year", type=int)
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/astgnn/<experiment>/<batch>.")
    parser.add_argument("--model-dir", type=Path, help="Fit and save models for independent prediction.")
    parser.add_argument("--log-dir", type=Path, help="Run and seed logs under logs/training/astgnn by default.")
    parser.add_argument("--checkpoint-dir", dest="checkpoint_root", type=Path,
                        help="Parent of the seed checkpoint directories. Defaults to <output-dir>/checkpoints.")
    parser.add_argument("--resume", action="store_true", help="Resume using the original run directory.")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--server-six-seeds", action="store_true",
                        help="Run six distinct seeds concurrently on four visible CUDA devices.")
    parser.add_argument("--workers", type=int, default=len(defaults.ensemble_seeds),
                        help="Number of seed processes; use 1 for sequential training.")
    parser.add_argument("--cpu-threads-per-worker", type=int,
                        help="PyTorch CPU threads per seed process. Parallel runs default to "
                             "available logical CPUs divided by workers, capped at four.")
    parser.add_argument("--cpu-interop-threads", type=int, help="PyTorch inter-op threads per seed process.")
    parser.add_argument("--seed-devices", nargs="+",
                        help="Optional device for each seed, in configured seed order.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    perf.add_arguments(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=defaults.ensemble_seeds)
    add_industry_prior_arguments(parser, defaults)
    # Shared experiment overlays may name a local single-file prediction output.
    args, defaults = parse_run(parser, defaults, argv=argv, ignored_fields={"experiment.output"})
    if args.output_dir is None:
        if args.resume:
            parser.error("--resume requires the original --output-dir.")
        args.experiment_name = args.experiment_name or "astgnn"
        args.output_dir = new_result_dir(args.experiment_name)
    return parser, args, defaults


def main():
    parser, args, defaults = parse_ensemble_args()
    args.experiment_name = args.experiment_name or args.output_dir.name
    args.log_dir = args.log_dir or training_log_dir(args.experiment_name, args.output_dir)
    args.checkpoint_root = args.checkpoint_root or args.output_dir / "checkpoints"
    print(f"Run directory: {args.output_dir.resolve()}", flush=True)
    # Reserve new output directories before opening a log that may be inside them.
    colocated_log = args.log_dir.resolve().is_relative_to(args.output_dir.resolve())
    if colocated_log:
        args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    description = f"experiment={args.experiment_name}, output={args.output_dir}"
    with run_log(args.log_dir / "main.log", "training", description) as logger:
        run_cli_ensemble(args, defaults, parser, logger, colocated_log)


def run_cli_ensemble(args, defaults, parser, logger, colocated_log):
    configure_server_layout(parser, args)
    if args.model_dir is not None and args.split_plan is None:
        parser.error("--model-dir requires prepared daily samples and --split-plan.")
    if args.split_plan is None:
        if not args.data.is_file() or args.data.suffix.lower() != ".parquet":
            parser.error("Supply a dataset directory with --split-plan, or an existing day-panel Parquet.")
        if args.first_prediction_year is None or args.last_prediction_year is None:
            parser.error("Legacy day panels require both prediction years.")
    industry_prior_options(parser, args)
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    perf.validate(parser, args)
    if args.perf_max_days is not None:
        parser.error("Use training.train for bounded benchmarks.")
    if args.perf_trace_offset is not None and len(args.seeds) != 1:
        parser.error("Detailed tracing requires one seed.")
    seeds = args.seeds
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("ensemble_seeds must contain at least one seed and no duplicates.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.cpu_threads_per_worker is not None and args.cpu_threads_per_worker < 1:
        parser.error("--cpu-threads-per-worker must be positive.")
    if args.cpu_interop_threads is not None and args.cpu_interop_threads < 1:
        parser.error("--cpu-interop-threads must be positive.")
    if args.seed_devices is not None and len(args.seed_devices) != len(seeds):
        parser.error("--seed-devices requires one device per configured seed.")

    import pyarrow

    if defaults.lgbols_enabled:
        require_lightgbm()
    devices = args.seed_devices or [args.device] * len(seeds)
    for device_name in dict.fromkeys(devices):
        resolve_device(device_name)
    run_config = defaults
    if args.perf_dir and args.perf_dir.resolve().is_relative_to(args.output_dir.resolve()):
        parser.error("--perf-dir must be outside the ensemble output directory.")
    perf.new_session(args)
    with perf.session(args, "ensemble", run_config, monitor=True):
        run_ensemble(args, run_config, seeds, devices, logger, colocated_log)


def run_ensemble(args, run_config, seeds, devices, logger, colocated_log):
    resolved_devices = [str(resolve_device(name, logger)) for name in devices]
    data = args.data
    with perf.span("input_fingerprints"):
        prepared_panel = open_daily_samples(data, args.split_plan, run_config)
        if prepared_panel is not None:
            years = prepared_panel.select_years(args.first_prediction_year, args.last_prediction_year)
            args.first_prediction_year, args.last_prediction_year = years[0], years[-1]
            inputs = prepared_panel.fingerprints(years)
        else:
            if args.first_prediction_year > args.last_prediction_year:
                raise ValueError("The prediction-year range must be ordered.")
            inputs = input_fingerprints(data)
        if not colocated_log:
            args.output_dir.mkdir(parents=True, exist_ok=args.resume)
        reuse_predictions = record_run_inputs(args, run_config, resolved_devices, inputs)
    args.input_fingerprints = inputs
    snapshot = args.output_dir / "resolved_config.json"
    write_run_snapshot(snapshot, args, run_config, inputs, seed_devices=resolved_devices)
    log_training_plan(logger, args, run_config, args.first_prediction_year,
                      args.last_prediction_year, seeds, resolved_devices, snapshot, prepared_panel)
    expected_groups = (args.last_prediction_year - args.first_prediction_year + 1) * len(seeds)
    completed_groups = reused_groups = 0
    pending = []
    prediction_paths = []
    for index, (seed, device_name) in enumerate(zip(seeds, devices), start=1):
        parquet_path = args.output_dir / f"predict{index}.parquet"
        prediction_paths.append(parquet_path)
        if (
            args.model_dir is None
            and reuse_predictions
            and parquet_path.with_suffix(VALIDATED_PREDICTION_SUFFIX).is_file()
            and parquet_path.is_file()
        ):
            reused = pd.read_parquet(parquet_path, columns=["prediction_year"])["prediction_year"].nunique()
            completed_groups += reused
            reused_groups += reused
            report(f"Reusing seed {seed}: {reused} groups, {completed_groups}/{expected_groups} complete.", logger)
            continue
        config = replace(run_config, random_seed=seed, device=device_name)
        pending.append((args, config, index, data))

    product = "models" if args.model_dir is not None else "predictions"
    with perf.span("seed_execution_wall"):
        worker_count = min(args.workers, len(pending))
        if worker_count == 1:
            if args.cpu_threads_per_worker is not None:
                torch.set_num_threads(args.cpu_threads_per_worker)
            if args.cpu_interop_threads is not None:
                torch.set_num_interop_threads(args.cpu_interop_threads)
            perf.effective_config(run_config)
            panel = prepared_panel if prepared_panel is not None else load_panel(args, run_config, data, logger)
            for job in pending:
                seed = job[1].random_seed
                try:
                    completed_groups += train_seed(*job, panel=panel)
                except Exception:
                    logger.error("Seed %d failed with %d/%d groups complete.", seed, completed_groups, expected_groups)
                    raise
                report(f"Seed {seed} published {product}, {completed_groups}/{expected_groups} groups complete.", logger)
        elif worker_count > 1:
            cpu_count = (getattr(os, "process_cpu_count", os.cpu_count)() or 1)
            cpu_threads = args.cpu_threads_per_worker or max(1, min(4, cpu_count // worker_count))
            report(f"Training {len(pending)} seeds with {worker_count} processes: "
                   f"{', '.join(f'{job[1].random_seed} on {job[1].device}' for job in pending)}", logger)
            report(f"Using {cpu_threads} PyTorch CPU threads per worker.", logger)
            cache_directory = (TemporaryDirectory(prefix="training-panel-", dir=args.output_dir)
                               if prepared_panel is None else nullcontext())
            with cache_directory as temporary:
                panel_path = None
                if temporary is not None:
                    panel_path = Path(temporary) / "panel.pt"
                    write_panel(panel_path, load_panel(args, run_config, data, logger))
                with perf.span("parallel_seed_jobs"):
                    with ProcessPoolExecutor(
                        max_workers=worker_count,
                        mp_context=get_context("spawn"),
                        initializer=configure_worker_threads,
                        initargs=(cpu_threads, args.cpu_interop_threads or 1),
                    ) as pool:
                        futures = {
                            pool.submit(train_seed, *job, panel=panel_path): job[1].random_seed
                            for job in pending
                        }
                        try:
                            for future in as_completed(futures):
                                seed = futures[future]
                                try:
                                    completed_groups += future.result()
                                except Exception:
                                    logger.error("Seed %d failed with %d/%d groups complete.",
                                                 seed, completed_groups, expected_groups)
                                    raise
                                report(f"Seed {seed} published {product}, "
                                       f"{completed_groups}/{expected_groups} groups complete.", logger)
                        finally:
                            for future in futures:
                                future.cancel()

    if args.model_dir is not None:
        logger.info("Published %d/%d model groups in %s.", completed_groups, expected_groups, args.model_dir)
        return

    with perf.span("ensemble_merge_save"):
        for seed, path in zip(seeds, prediction_paths):
            if not path.is_file():
                raise FileNotFoundError(f"Seed {seed} is missing {path}; {completed_groups}/{expected_groups} groups complete.")
        predictions = [pd.read_parquet(path, engine="pyarrow") for path in prediction_paths]
        combined = mean_predictions(predictions)
        output = args.output_dir / "predict.parquet"
        write_parquet(combined, output)
        logger.info("Prediction keys matched; equal-weight ensemble published %s, seeds=%s, "
                    "groups=%d/%d, reused_groups=%d, valid_scores=%d",
                    output, seeds, completed_groups, expected_groups, reused_groups, len(combined))


if __name__ == "__main__":
    main()
