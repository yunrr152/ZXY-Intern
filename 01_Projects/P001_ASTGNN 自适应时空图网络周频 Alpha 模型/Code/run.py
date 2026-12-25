"""Build data, train ASTGNN models, and independently predict or replay scores."""

import argparse
import json
from os import link
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path("configs/dataset/D1.json")


def project_path(path):
    return (ROOT / path).resolve()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def call_module(module, arguments):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)], cwd=ROOT, check=True)


def read_dataset_config(path):
    from dataset.build_day_dataset import RAW_FEATURES
    from utils.logger import dataset_identity

    config = read_json(project_path(path))
    directory = project_path(config["dataset_dir"])
    if dataset_identity(directory) != (config["dataset_prefix"], config["period"]):
        raise ValueError("Dataset version or period does not match dataset_dir.")
    if config["features"] != list(RAW_FEATURES) or config["source_fields"] != list(RAW_FEATURES.values()):
        raise ValueError("Dataset feature names, source fields or order differ from the builder.")
    if config["stock_pool"] != "advanceWholeMarketNew":
        raise ValueError("The day dataset builder requires the advanceWholeMarketNew stock pool.")
    window, start, end = (config[key] for key in ("seq_len", "target_start_offset", "target_end_offset"))
    if any(type(value) is not int for value in (window, start, end)) or window < 1 or not 0 < start < end:
        raise ValueError("Invalid dataset window or target offsets.")
    return config, directory


def select_split(data, directory, settings, first_year, last_year, *, build=False):
    from training.daily_samples import file_digest
    from training.rolling import calendar_digest, default_split_name, matches_split, trading_calendar

    if type(first_year) is not int or type(last_year) is not int or not 1 <= first_year <= last_year < 9999:
        raise ValueError("Invalid rolling prediction year range.")
    manifest_path = directory / "manifest.json"
    source = project_path(data["input_panel"])
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if (manifest["version"] != 1 or manifest["features"] != data["features"]
                or manifest["source_fields"] != data["source_fields"] or manifest["seq_len"] != data["seq_len"]
                or manifest["target_offsets"] != [data["target_start_offset"], data["target_end_offset"]]):
            raise ValueError(f"Existing samples do not match the dataset config: {manifest_path}")
        if build and source.is_file() and manifest["source_panel_sha256"] != file_digest(source):
            raise ValueError(f"Existing samples were built from a different panel: {source}")
        digest = file_digest(manifest_path)
        market_digest = calendar_digest(trading_calendar(manifest["calendar"], data["target_start_offset"]))
        years = {str(year) for year in range(first_year, last_year + 1)}
        for candidate in sorted((directory / "splits").glob("*.json")):
            plan = read_json(candidate)
            if matches_split(plan, digest, market_digest, settings, years):
                print(f"Using rolling split {candidate}", flush=True)
                return candidate
        builder_args = ["--existing-dataset", directory]
    else:
        digest = market_digest = None
        builder_args = [
            "--input-panel", source, "--dataset-dir", directory,
            "--seq-len", data["seq_len"], "--target-start-offset", data["target_start_offset"],
            "--target-end-offset", data["target_end_offset"],
        ]
    if not build:
        raise FileNotFoundError(f"No matching dataset and rolling split at {directory}. Run build or all.")
    name = default_split_name(directory / "splits", first_year, last_year, settings, digest, market_digest)
    builder_args.extend((
        "--first-prediction-year", first_year, "--last-prediction-year", last_year, "--split-name", name,
    ))
    for key, value in settings.items():
        builder_args.extend(("--" + key.replace("_", "-"), value))
    call_module("dataset.build_day_dataset", builder_args)
    return directory / "splits" / f"{name}.json"


def train(args, data, directory):
    from training.daily_samples import PREPARATION_SETTINGS
    from training.ensemble import parse_ensemble_args
    from training.predict import model_path
    from training.train import parse_training_args
    from utils.logger import training_log_dir

    output = project_path(args.output)
    if output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Use separate dataset and experiment directories.")
    manifest_path = output / "run.json"
    if manifest_path.exists() or (output / "predict.parquet").exists():
        raise FileExistsError(f"This experiment already has completed results: {output}")
    if output.exists() and not args.resume:
        raise FileExistsError(f"Experiment directory already exists: {output}. Use a new --output or --resume.")

    arguments = [
        "--config", project_path(args.config), "--data", directory,
        "--model-dir", output / "models", "--checkpoint-dir", output / "checkpoints",
    ]
    for override in args.override:
        arguments.extend(("--override", project_path(override)))
    if args.device:
        arguments.extend(("--device", args.device))
    if args.epochs is not None:
        arguments.extend(("--epochs", args.epochs))
    if args.resume:
        arguments.append("--resume")
    if args.ensemble:
        module, parse = "training.ensemble", parse_ensemble_args
        arguments.extend(("--output-dir", output))
    else:
        module, parse = "training.train", parse_training_args
        arguments.extend(("--output", output / "predict.parquet"))

    _, resolved, config = parse(list(map(str, arguments)))
    for key in ("seq_len", "target_start_offset", "target_end_offset"):
        if getattr(config, key) != data[key]:
            raise ValueError(f"Dataset and training config disagree on {key}.")
    first = resolved.first_prediction_year or data["rolling"]["first_prediction_year"]
    last = resolved.last_prediction_year or data["rolling"]["last_prediction_year"]
    settings = {key: getattr(config, key) for key in PREPARATION_SETTINGS}
    split = select_split(data, directory, settings, first, last, build=args.stage == "all")
    arguments.extend(("--split-plan", split, "--first-prediction-year", first, "--last-prediction-year", last))
    log_dir = project_path(args.log_dir) if args.log_dir else training_log_dir(resolved.experiment_name or output.name)
    if args.ensemble:
        arguments.extend(("--log-dir", log_dir))
    else:
        arguments.extend(("--log-file", log_dir / f"seed_{config.random_seed}.log"))
    call_module(module, arguments)

    snapshot = read_json(output / "resolved_config.json")
    seeds = snapshot["arguments"]["seeds"] if args.ensemble else [snapshot["model"]["random_seed"]]
    devices = (snapshot["runtime"]["seed_devices"] if args.ensemble else [snapshot["runtime"]["device"]])
    for year in range(first, last + 1):
        for seed in seeds:
            path = model_path(output / "models", year, seed)
            if not path.is_file():
                raise FileNotFoundError(f"Training did not publish {path}.")
    run = {
        "version": 1, "prediction_years": [first, last], "seeds": seeds,
        "devices": devices, "log_dir": str(log_dir),
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(run, stream, indent=2)
        stream.write("\n")
    try:
        link(temporary, manifest_path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Training state saved: {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    build = stages.add_parser("build", help="Build or reuse decision-day samples and rolling splits.")
    build.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET)
    for stage in ("train", "all"):
        stage_parser = stages.add_parser(stage, help="Fit models." if stage == "train" else "Build, fit and predict.")
        stage_parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET)
        stage_parser.add_argument("--config", type=Path, required=True)
        stage_parser.add_argument("--override", type=Path, action="append", default=[])
        stage_parser.add_argument("--output", type=Path, required=True)
        stage_parser.add_argument("--ensemble", action="store_true")
        stage_parser.add_argument("--device")
        stage_parser.add_argument("--epochs", type=int)
        stage_parser.add_argument("--log-dir", type=Path)
        stage_parser.add_argument("--resume", action="store_true")
    for stage in ("predict", "replay"):
        stage_parser = stages.add_parser(stage, help="Score saved models." if stage == "predict" else "Compare against saved predictions.")
        stage_parser.add_argument("--output", type=Path, required=True)
        stage_parser.add_argument("--device")

    args = parser.parse_args()
    try:
        if args.stage in {"build", "train", "all"}:
            data, directory = read_dataset_config(args.dataset_config)
            if args.stage == "build":
                from training.daily_samples import PREPARATION_SETTINGS

                rolling = data["rolling"]
                settings = {key: rolling[key] for key in PREPARATION_SETTINGS}
                select_split(data, directory, settings, rolling["first_prediction_year"],
                             rolling["last_prediction_year"], build=True)
            else:
                train(args, data, directory)
        if args.stage in {"predict", "replay", "all"}:
            prediction_args = ["--output", project_path(args.output)]
            if args.device:
                prediction_args.extend(("--device", args.device))
            if args.stage == "replay":
                prediction_args.append("--replay")
            call_module("training.predict", prediction_args)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())

