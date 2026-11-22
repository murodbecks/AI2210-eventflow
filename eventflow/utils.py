import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pytz
from sklearn.utils import check_random_state

# torch is only needed by set_seed (and, later, deep models). Tabular runs
# must survive without it — including a torch install with broken CUDA libs
# (ImportError) or missing shared objects (OSError at import time).
try:
    import torch
except (ImportError, OSError):  # pragma: no cover - depends on environment
    torch = None

SEED = 42
IS_GPU_AVAILABLE = bool(torch and torch.cuda.is_available())

GST_TIMEZONE = pytz.timezone("Asia/Dubai")  # GST is UTC+4

TRAIN_DATA_PATH = "data/eventflow_train.csv"
TEST_DATA_PATH = "data/eventflow_test.csv"
TEST_LABELS_PATH = "data/eventflow_test_labels.csv"

TARGET_COL = "event_type"

WANDB_PROJECT = "eventflow-experimental"
WANDB_ENTITY = "bayesed-AI2210-eventflow"


def load_env(path: str | Path = ".env") -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a .env file into ``os.environ``.

    Existing environment variables are never overwritten; values are never
    printed or logged. Returns the parsed mapping (without echoing values).
    """
    env_path = Path(path)
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)
            values[key] = value
    return values


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Ensures deterministic behavior in PyTorch
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    try:
        check_random_state(seed)
    except Exception as exc:
        print(f"sklearn random state warning: {exc}")

    print(f"✅ All seeds set to {seed}. Reproducibility mode: ON")


def timestamp() -> str:
    return datetime.now(GST_TIMEZONE).strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    print(f"current time is: {timestamp()}")
