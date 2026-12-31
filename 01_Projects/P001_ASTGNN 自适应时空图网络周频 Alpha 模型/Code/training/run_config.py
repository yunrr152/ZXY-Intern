"""Resolve experiment configuration through the existing training entry points."""

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from config import ModelConfig
from dataset.day import FEATURES
from training.rolling import LEGACY_OPENING_YEAR_SPLIT_VERSION, MARKET_CALENDAR


@dataclass
class TrainingConfig(ModelConfig):
    prediction_objective: str = "mse"
    adv_objective: str = "prediction"
    rankic_temperature: float = 0.1
    min_window_coverage: float = 0.8
    window_fill: str = "forward"
    window_normalization: str = "standardized"
    lgbols_enabled: bool = True
    lgbols_min_data_in_leaf: int = 0
    lgbols_ndcg_at: int = 50
    lgbols_relevance_bins: int = 5

#将参数改为分组的，进行已有参数的映射，不需要改变原有参数的读取方式
FIELDS = {
    "experiment": "name output_dir output factor_dir factor_file export_lookback_years",
    "data": "data split_plan source_root start_date end_date seq_len num_features training_years "
            "target_start_offset target_end_offset winsorize_mad_multiplier min_stocks_per_cross_section "
            "min_window_coverage window_fill window_normalization",
    "rolling": "first_prediction_year last_prediction_year prediction_year train_start_year",
    "runtime": "device seed:random_seed ensemble_seeds workers seed_devices server_six_seeds cpu_threads_per_worker cpu_interop_threads",
    "model.resnet": "enabled:use_resnet",
    "model.gru": "hidden_dim:gru_hidden_dim",
    "model.tgc": "hidden_dim:tgc_hidden_dim graph_embed_dim embedding_init_std:tgc_embedding_init_std",
    "model.factor_predictor": "num_factors",
    "model.batch_norm": "eps:batch_norm_eps momentum:batch_norm_momentum affine:batch_norm_affine "
                        "track_running_stats:batch_norm_track_running_stats",
    "loss": "prediction_objective rankic_temperature lambda_orth lambda_adv lambda_gp industry_prior_dir",
    "adversarial": "objective:adv_objective steps:adv_steps epsilon:adv_epsilon step_size:adv_step_size",
    "training": "epochs",
    "training.optimizer": "learning_rate weight_decay beta1:adam_beta1 beta2:adam_beta2 "
                          "eps:adam_eps amsgrad:adam_amsgrad",
    "lightgbm": "enabled:lgbols_enabled lookback_years:lgbols_lookback_years "
                "num_boost_round:lgbols_num_boost_round "
                "objective:lgbols_objective boosting_type:lgbols_boosting_type "
                "learning_rate:lgbols_learning_rate num_leaves:lgbols_num_leaves "
                "num_threads:lgbols_num_threads verbosity:lgbols_verbosity "
                "min_data_in_leaf:lgbols_min_data_in_leaf ndcg_at:lgbols_ndcg_at "
                "relevance_bins:lgbols_relevance_bins",
    "checkpoint": "resume directory:checkpoint_dir every_epochs:checkpoint_every_epochs "
                  "every_training_days:checkpoint_every_training_days",
    "profiling": "directory:perf_dir day_breakdown:perf_day_breakdown sample_every:perf_sample_every "
                 "trace_epoch:perf_trace_epoch trace_offset:perf_trace_offset trace_steps:perf_trace_steps "
                 "max_days:perf_max_days max_epoch:perf_max_epoch",
}

#将多层配置展开，并且进行合法性检查
def flatten(document, prefix=""):
    if not isinstance(document, dict):
        raise ValueError(f"{prefix or 'configuration'} must be a mapping")
    for key, value in document.items():
        if not isinstance(key, str):
            raise ValueError("Configuration keys must be strings")
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            if not any(group == path or group.startswith(path + ".") for group in FIELDS):
                raise ValueError(f"Unknown configuration group: {path}")
            yield from flatten(value, path)
        else:
            yield path, value

#参数类型检查
def typed(value, expected, label):
    if expected is float:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    elif type(value) is expected:
        return value
    raise ValueError(f"{label} must be {expected.__name__}")


def parse_run(parser, defaults, *, argv=None, model_prefix=None, ignored_fields=()):
    #新增两个命令行参数，可以调用yaml文件或者直接指定实验配置
    parser.add_argument("--config", type=Path, help="Base experiment configuration (JSON or YAML).")
    parser.add_argument("--override", type=Path, action="append", default=[], help="Experiment configuration overlay (JSON or YAML).")
    selector = type(parser)(add_help=False, allow_abbrev=False)
    selector.add_argument("--config", type=Path)
    selector.add_argument("--override", type=Path, action="append", default=[])
    selected, _ = selector.parse_known_args(argv)
    #默认关闭resnet，当前数据还不需要
    defaults = replace(defaults, use_resnet=False)
    
    #建立完整的参数映射，转化为字典
    fields = {}
    for group, declarations in FIELDS.items():
        for declaration in declarations.split():
            key, _, dest = declaration.partition(":")
            fields[f"{group}.{key}"] = dest or key
    model_values = asdict(defaults)
    actions = {action.dest: action for action in parser._actions}
    aliases = {"random_seed": "seed", "ensemble_seeds": "seeds"}
    name = None
    try:
        overrides = {}
        # 按指定顺序加载配置，后读取的文件覆盖先前的同名参数。
        for path in ([selected.config] if selected.config else []) + selected.override:
            text = path.read_text(encoding="utf-8-sig")
            if path.suffix.lower() == ".json":
                try:
                    document = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            else:
                import yaml

                try:
                    document = yaml.safe_load(text)
                except yaml.YAMLError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            overrides.update(flatten(document))
        for label, value in overrides.items():
            if label in ignored_fields:
                continue
            if label not in fields:
                raise ValueError(f"Unknown or unavailable configuration field: {label}")
            dest = fields[label]
            if dest == "name":
                name = typed(value, str, label)
                continue
            action = actions.get(aliases.get(dest, dest))
            if action is None and (dest not in model_values or (model_prefix and not dest.startswith(model_prefix))):
                raise ValueError(f"{label} is unavailable for this entry point")
            if action is None and dest in aliases:
                raise ValueError(f"{label} is unavailable for this entry point")
            if action and action.type is not None:
                expected = action.type
            elif dest in model_values:
                expected = type(model_values[dest])
            elif action.nargs == "+":
                expected = str
            else:
                expected = bool
            if action and action.nargs == "+":
                value = [typed(item, expected, label) for item in typed(value, list, label)]
                if not value:
                    raise ValueError(f"{label} requires at least one item")
            elif value is None and action and not action.required and action.default is None:
                pass
            elif expected is Path:
                value = Path(typed(value, str, label))
            else:
                value = typed(value, expected, label)
            if action:
                action.default = value
                action.required = False
            else:
                model_values[dest] = value
        #读取真正的命令行参数，再同步到model_values
        args = parser.parse_args(argv)
        for key in model_values:
            action = actions.get(aliases.get(key, key))
            if action:
                value = getattr(args, action.dest)
                model_values[key] = str(value) if isinstance(value, Path) else value
        model_values["ensemble_seeds"] = tuple(model_values["ensemble_seeds"])
        config = replace(defaults, **model_values)
        validate_model(config)
    except (ValueError, OSError, ImportError, OverflowError) as exc:
        parser.error(str(exc))
    args.experiment_name = name
    return args, config


def validate_model(config):
    if config.use_resnet:
        raise ValueError("The training entry points supply 3-D day windows; ResNet requires 4-D input")
    if config.num_features != len(FEATURES):
        raise ValueError(f"Day panel input requires exactly {len(FEATURES)} features")
    positive = (
        "seq_len", "gru_hidden_dim",
        "tgc_hidden_dim", "graph_embed_dim", "num_factors", "training_years", "epochs",
        "checkpoint_every_epochs", "checkpoint_every_training_days", "adv_steps",
        "learning_rate", "adam_eps", "batch_norm_eps",
        "tgc_embedding_init_std", "winsorize_mad_multiplier",
    )
    for key in positive:
        if getattr(config, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if config.prediction_objective not in ("mse", "ic", "rankic"):
        raise ValueError("Prediction objective must be mse, ic or rankic")
    if config.adv_objective not in ("prediction", "mse"):
        raise ValueError("adversarial.objective must be prediction or mse")
    if not math.isfinite(config.rankic_temperature) or config.rankic_temperature <= 0:
        raise ValueError("loss.rankic_temperature must be finite and positive")
    for key in ("lambda_orth", "lambda_adv", "lambda_gp", "weight_decay"):
        if not math.isfinite(getattr(config, key)) or getattr(config, key) < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config.window_fill not in {"zero", "forward"}:
        raise ValueError("data.window_fill must be zero or forward")
    if config.window_normalization not in {"standardized", "relative_to_end", "fully_preprocessed", "rolling_standardized"}:
        raise ValueError("Unsupported data.window_normalization")
    if not 0 <= config.min_window_coverage <= 1:
        raise ValueError("Minimum window coverage must be in [0, 1]")
    if not 0 < config.target_start_offset < config.target_end_offset:
        raise ValueError("Target offsets must satisfy 0 < start < end")
    if not all(0 <= beta < 1 for beta in (config.adam_beta1, config.adam_beta2)):
        raise ValueError("AdamW betas must be in [0, 1)")
    if not 0 <= config.batch_norm_momentum <= 1:
        raise ValueError("BatchNorm momentum must be in [0, 1]")
    if config.lambda_adv and min(config.adv_epsilon, config.adv_step_size) <= 0:
        raise ValueError("IFGSM epsilon and step size must be positive when enabled")
    if config.min_stocks_per_cross_section < 2:
        raise ValueError("Minimum cross-section size must be at least two")
    if not config.lgbols_enabled:
        return
    if not 1 <= config.lgbols_lookback_years <= config.training_years:
        raise ValueError("LightGBM lookback must fit within the training period")
    if min(config.lgbols_num_boost_round, config.lgbols_learning_rate) <= 0:
        raise ValueError("LightGBM boosting rounds and learning rate must be positive")
    if config.lgbols_num_leaves < 2:
        raise ValueError("LightGBM leaves must be at least two")
    if config.lgbols_min_data_in_leaf < 0 or config.lgbols_ndcg_at < 1:
        raise ValueError("LightGBM min_data_in_leaf must be nonnegative and ndcg_at must be positive")
    if not 2 <= config.lgbols_relevance_bins <= 31:
        raise ValueError("LightGBM relevance_bins must be in [2, 31] for the default label gains")
    if config.lgbols_num_threads < 1:
        raise ValueError("LightGBM thread count must be positive")

#生成数据指纹，计算两个原始文件的哈希值，文件变化后不会使用正确的checkpoint
def input_fingerprints(data):
    digest = hashlib.sha256()
    with Path(data).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "day_panel": digest.hexdigest(),
        # 日期规则相同，保留大 Parquet 路径已有断点的指纹。
        "rolling_split_version": LEGACY_OPENING_YEAR_SPLIT_VERSION,
        "market_calendar": (
            hashlib.sha256(MARKET_CALENDAR.read_bytes()).hexdigest() if MARKET_CALENDAR.is_file() else None
        ),
    }


#生成checkpoint用于恢复检验的身份码
def checkpoint_identity(config, inputs):
    settings = asdict(config)
    if config.adv_objective == "prediction":
        settings.pop("adv_objective")
    if config.prediction_objective != "rankic":
        settings.pop("rankic_temperature")
    for key in ("checkpoint_dir", "checkpoint_every_epochs", "checkpoint_every_training_days",
                "ensemble_seeds", "industry_prior_dir"):
        settings.pop(key)
    for key, default in (("lgbols_min_data_in_leaf", 0), ("lgbols_ndcg_at", 50),
                         ("lgbols_relevance_bins", 5), ("prediction_objective", "mse"),
                         ("window_normalization", "standardized"), ("lgbols_enabled", True)):
        if settings.get(key) == default:
            settings.pop(key)
    return {"schema_version": 1, "model": settings, "inputs": inputs}

#checkpoint的配置比对
def verify_checkpoint_identity(recorded, current):
    if recorded is None:
        if current is not None:
            if current["model"].get("lgbols_enabled") is False:
                raise ValueError("Direct ASTGNN scoring requires a checkpoint with a matching configuration.")
            if current["model"].get("window_normalization") in {"relative_to_end", "fully_preprocessed", "rolling_standardized"}:
                raise ValueError("This window mode requires a checkpoint with a matching configuration.")
        warnings.warn("Legacy checkpoint has no configuration or data fingerprints.", stacklevel=2)
    elif current is None or recorded != current:
        raise ValueError("Checkpoint configuration or input fingerprints differ from this run.")

#记录实际运行配置
def write_run_snapshot(path, args, config, inputs, **resolved):
    arguments = {key: value for key, value in vars(args).items()
                 if key not in {"input_fingerprints"}}
    snapshot = {
        "schema_version": 1,
        "arguments": arguments,
        "model": asdict(config),
        "inputs_sha256": inputs,
        "runtime": {"torch": str(torch.__version__), **resolved},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, default=str) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
