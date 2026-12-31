"""Build data, train ASTGNN models, and independently predict or replay scores."""

import argparse
import json
from os import link
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path("configs/dataset/astgnn/D1.json")


def project_path(path):
    return (ROOT / path).resolve() #相对路径从 Code 开始解析，绝对路径则直接解析。


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def call_module(module, arguments):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, arguments)], cwd=ROOT, check=True)

#定义读取数据配置的函数
def read_dataset_config(path):
    from dataset.build_day_dataset import RAW_FEATURES
    from utils.logger import dataset_identity

    config = read_json(project_path(path))
    directory = project_path(config["dataset_dir"])
    #对比目录里识别出的身份与配置声明。
    if dataset_identity(directory) != (config["dataset_prefix"], config["period"]):
        raise ValueError("Dataset version or period does not match dataset_dir.")
    #校验特征名列表、源字段名列表。
    if config["features"] != list(RAW_FEATURES) or config["source_fields"] != list(RAW_FEATURES.values()):
        raise ValueError("Dataset feature names, source fields or order differ from the builder.")
    #检查配置指定的股票池是否符合当前建库器的要求。
    if config["stock_pool"] != "advanceWholeMarketNew":
        raise ValueError("The day dataset builder requires the advanceWholeMarketNew stock pool.")
    window, start, end = (config[key] for key in ("seq_len", "target_start_offset", "target_end_offset"))
    if any(type(value) is not int for value in (window, start, end)) or window < 1 or not 0 < start < end:
        raise ValueError("Invalid dataset window or target offsets.")
    return config, directory


def select_preprocessed_split(data, directory, source, settings, first_year, last_year, *, build):
    """按预处理建库配置生成全期样本，训练可以只选清单中的部分年份。"""
    from dataclasses import asdict
    from dataset.d2.config import DatasetConfig, FrozenConfig, RollingConfig
    from training.daily_samples import PREPARATION_SETTINGS, file_digest, validate_preprocessed
    from training.rolling import calendar_digest, trading_calendar

    rolling = data["rolling"]
    expected = {key: rolling[key] for key in PREPARATION_SETTINGS}
    if settings != expected:
        raise ValueError("Dataset and training preprocessing settings must match.")
    config_type = {"astgnn/D2": RollingConfig, "astgnn/D3": FrozenConfig, "astgnn/D4": DatasetConfig}[data["dataset_prefix"]]
    mode = "rolling_standardized" if config_type is RollingConfig else "fully_preprocessed"
    if settings["window_normalization"] != mode:
        raise ValueError(f'{data["dataset_prefix"]} requires {mode}.')
    config = config_type(
        seq_len=data["seq_len"],
        target_start_offset=data["target_start_offset"],
        target_end_offset=data["target_end_offset"],
        training_years=rolling["training_years"],
        first_prediction_year=rolling["first_prediction_year"],
        last_prediction_year=rolling["last_prediction_year"],
        min_window_coverage=rolling["min_window_coverage"],
        mad_n=rolling["winsorize_mad_multiplier"],
        **data["preprocessing"],
    )
    if first_year < config.first_prediction_year or last_year > config.last_prediction_year:
        raise ValueError("Requested prediction years fall outside the dataset configuration.")
    manifest_path = directory / "manifest.json"
    if build and not manifest_path.exists():
        from dataset.d2.build import build_dataset
        build_dataset(source, directory, config)
    elif build and source.is_file() and read_json(manifest_path)["source_panel_sha256"] != file_digest(source):
        raise ValueError("Dataset was built from a different input panel. Select a new period directory.")

    manifest = read_json(manifest_path)
    name = f"rolling_{config.first_prediction_year}_{config.last_prediction_year}.json"
    path = directory / "splits" / name
    plan = read_json(path)
    params = validate_preprocessed(directory, manifest, plan, settings)
    calendar = trading_calendar(manifest["calendar"], config.target_start_offset)
    if (manifest["dataset_prefix"] != config.dataset_prefix or params != asdict(config)
            or manifest["period"] != data["period"]
            or manifest["features"] != data["features"] or manifest["source_fields"] != data["source_fields"]
            or manifest["seq_len"] != config.seq_len
            or manifest["target_offsets"] != [config.target_start_offset, config.target_end_offset]
            or file_digest(manifest_path) != plan["manifest_sha256"]
            or calendar_digest(calendar) != plan["calendar_sha256"]
            or any(str(year) not in plan["years"] for year in range(first_year, last_year + 1))):
        raise ValueError("Samples or split differ from the requested dataset configuration.")
    print(f"Using {config.dataset_prefix} split {path}", flush=True)
    return path


#寻找切分数据，必要时建库
def select_split(data, directory, settings, first_year, last_year, *, build=False):
    from training.daily_samples import file_digest #导入计算文件内容指纹的函数，用来核对数据来源。
    from training.rolling import calendar_digest, default_split_name, matches_split, trading_calendar

    if type(first_year) is not int or type(last_year) is not int or not 1 <= first_year <= last_year < 9999:
        raise ValueError("Invalid rolling prediction year range.")
    manifest_path = directory / "manifest.json" #得到日样本清单的位置。
    source = project_path(data["input_panel"])
    
    if data["dataset_prefix"] in {"astgnn/D2", "astgnn/D3", "astgnn/D4"}:
        return select_preprocessed_split(data, directory, source, settings, first_year, last_year, build=build)
    if settings["window_normalization"] in {"fully_preprocessed", "rolling_standardized"}:
        raise ValueError("Select the matching D2, D3 or D4 --dataset-config for preprocessed training.")
    #若日样本已经生成，可以复用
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
        #依文件名顺序检查每份 JSON。
        for candidate in sorted((directory / "splits").glob("*.json")):
            plan = read_json(candidate)
            if matches_split(plan, digest, market_digest, settings, years):
                print(f"Using rolling split {candidate}", flush=True)
                return candidate
        builder_args = ["--existing-dataset", directory]
    else: #没找到日样本清单时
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


def build(args):
    """Prepare samples and rolling splits using the dataset config."""
    data, directory = read_dataset_config(args.dataset_config)
    from training.daily_samples import PREPARATION_SETTINGS

    rolling = data["rolling"]
    settings = {key: rolling[key] for key in PREPARATION_SETTINGS}
    select_split(
        data, directory, settings, rolling["first_prediction_year"],
        rolling["last_prediction_year"], build=True,
    )


def train(args, *, build_if_needed=False):
    """Fit and publish models using the effective training config."""
    data, directory = read_dataset_config(args.dataset_config)
    from training.daily_samples import PREPARATION_SETTINGS
    from training.ensemble import parse_ensemble_args
    from training.predict import model_path
    from training.train import parse_training_args
    from utils.logger import training_log_dir

    if args.resume and args.output is None:
        raise ValueError("--resume requires --output with the original batch directory.")
    output = project_path(args.output) if args.output is not None else None

    arguments = ["--config", project_path(args.config), "--data", directory]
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
        output_flag = "--output-dir"
    else:
        module, parse = "training.train", parse_training_args
        output_flag = "--output"

    parse_arguments = arguments.copy()
    if output is not None:
        parse_arguments.extend((output_flag, output if args.ensemble else output / "predict.parquet"))
    _, resolved, config = parse(list(map(str, parse_arguments)))
    if output is None:
        output = project_path(resolved.output_dir if args.ensemble else resolved.output.parent)
    if output.is_relative_to(directory) or directory.is_relative_to(output):
        raise ValueError("Use separate dataset and experiment directories.")
    manifest_path = output / "run.json"
    if manifest_path.exists() or (output / "predict.parquet").exists():
        raise FileExistsError(f"This experiment already has completed results: {output}")
    if output.exists() and not args.resume:
        raise FileExistsError(f"Experiment directory already exists: {output}. Use a new --output or --resume.")
    arguments.extend((
        output_flag, output if args.ensemble else output / "predict.parquet",
        "--model-dir", output / "models", "--checkpoint-dir", output / "checkpoints",
    ))
    for key in ("seq_len", "target_start_offset", "target_end_offset"):
        if getattr(config, key) != data[key]:
            raise ValueError(f"Dataset and training config disagree on {key}.")
    first = resolved.first_prediction_year or data["rolling"]["first_prediction_year"]
    last = resolved.last_prediction_year or data["rolling"]["last_prediction_year"]
    settings = {key: getattr(config, key) for key in PREPARATION_SETTINGS}
    split = select_split(data, directory, settings, first, last, build=build_if_needed)
    arguments.extend(("--split-plan", split, "--first-prediction-year", first, "--last-prediction-year", last))
    log_dir = (project_path(args.log_dir) if args.log_dir
               else training_log_dir(resolved.experiment_name or output.name, output))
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
    return output


def predict(args, *, replay=False):
    """Score saved models or compare the scores with saved predictions."""
    arguments = ["--output", project_path(args.output)]
    if args.device:
        arguments.extend(("--device", args.device))
    if replay:
        arguments.append("--replay")
    call_module("training.predict", arguments)


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    build_parser = stages.add_parser("build", help="Build or reuse decision-day samples and rolling splits.")
    build_parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET)
    for stage in ("train", "all"):
        stage_parser = stages.add_parser(stage, help="Fit models." if stage == "train" else "Build, fit and predict.")
        stage_parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET)
        stage_parser.add_argument("--config", type=Path, required=True)
        stage_parser.add_argument("--override", type=Path, action="append", default=[])
        stage_parser.add_argument("--output", type=Path, help="Defaults to results/astgnn/<experiment>/<batch>.")
        stage_parser.add_argument("--ensemble", action="store_true")
        stage_parser.add_argument("--device")
        stage_parser.add_argument("--epochs", type=int)
        stage_parser.add_argument("--log-dir", type=Path)
        stage_parser.add_argument("--resume", action="store_true")
    for stage in ("predict", "replay"):
        stage_parser = stages.add_parser(stage, help="Score saved models." if stage == "predict" else "Compare against saved predictions.")
        stage_parser.add_argument("--output", type=Path, required=True)
        stage_parser.add_argument("--device")

    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    try:
        if args.stage == "build":
            build(args)
        elif args.stage == "train":
            train(args)
        elif args.stage == "predict":
            predict(args)
        elif args.stage == "replay":
            predict(args, replay=True)
        elif args.stage == "all":
            args.output = train(args, build_if_needed=True)
            predict(args)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
