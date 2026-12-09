import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
IS_GPU_AVAILABLE = torch.cuda.is_available()

TRAIN_DATA_PATH = "data/eventflow_train.csv"
TEST_DATA_PATH = "data/eventflow_test.csv"
TEST_LABELS_PATH = "data/eventflow_test_labels.csv"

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
    """Seed Python, NumPy and PyTorch (every device); cuDNN runs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
