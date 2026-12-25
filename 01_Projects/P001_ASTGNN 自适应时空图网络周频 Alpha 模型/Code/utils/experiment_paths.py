"""Default locations for ASTGNN training artifacts."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4


ASTGNN_FAMILY = "astgnn"
RESULT_ROOT = Path(__file__).resolve().parents[1] / "results" / ASTGNN_FAMILY


def experiment_path(experiment):
    if experiment in {"", ".", ".."} or any(char in experiment for char in "/\\:"):
        raise ValueError(f"Invalid experiment name: {experiment!r}")
    return Path(experiment)


def new_result_dir(experiment):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    batch = f"{timestamp}_{uuid4().hex[:8]}"
    return RESULT_ROOT / experiment_path(experiment) / batch
