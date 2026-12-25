"""Shared file logs for dataset builds and training runs."""

from contextlib import contextmanager, nullcontext
from datetime import date
import logging
from pathlib import Path
import re
from time import perf_counter

from tqdm import tqdm

from utils.experiment_paths import ASTGNN_FAMILY, RESULT_ROOT, experiment_path


LOG_ROOT = Path(__file__).resolve().parents[1] / "logs"


def dataset_identity(path):
    """Return the dataset version and period when the path follows family/Dn/Pn."""
    family, version, period = ("", "", "", *Path(path).parts)[-3:]
    if family and re.fullmatch(r"D[0-9]+", version) and re.fullmatch(r"P[0-9]+", period):
        return f"{family}/{version}", period
    return None, None


def dataset_log_path(path):
    prefix, period = dataset_identity(path)
    directory = LOG_ROOT / "dataset"
    directory = directory / prefix / period if prefix else directory / Path(path).stem
    return directory / f"{date.today():%Y%m%d}.log"


def training_log_dir(experiment, output_dir=None):
    directory = LOG_ROOT / "training" / ASTGNN_FAMILY
    if output_dir is not None:
        output_dir = output_dir.resolve()
        if output_dir.is_relative_to(RESULT_ROOT):
            relative = output_dir.relative_to(RESULT_ROOT)
            if len(relative.parts) >= 2:
                return directory / relative
    return directory / experiment_path(experiment)


@contextmanager
def run_log(path, module, description):
    """Append a run's messages and close its file without affecting other logs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.Logger(module, logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%Y%m%d %H:%M:%S",
    ))
    logger.addHandler(handler)
    started = perf_counter()
    try:
        logger.info("Started %s", description)
        yield logger
    except BaseException:
        logger.exception("Failed %s after %.2fs", description, perf_counter() - started)
        raise
    else:
        logger.info("Completed %s in %.2fs", description, perf_counter() - started)
    finally:
        logger.removeHandler(handler)
        handler.close()


@contextmanager
def single_seed_logs(experiment, seed, output, log_file=None):
    directory = log_file.parent if log_file else training_log_dir(experiment, output.parent)
    main_path = directory / "main.log"
    seed_path = log_file or directory / f"seed_{seed}.log"
    with run_log(main_path, "training", f"experiment={experiment}, output={output}") as main_logger:
        detail = nullcontext(main_logger) if seed_path.resolve() == main_path.resolve() else run_log(
            seed_path, "training", f"experiment={experiment}, seed={seed}, output={output}",
        )
        with detail as seed_logger:
            yield main_logger, seed_logger


def report(message, logger=None):
    tqdm.write(message)
    if logger is not None:
        logger.info(message)


def stage(index, total, message, logger=None):
    report(f"[{index}/{total}] {message}", logger)
