import os
import random
from datetime import datetime

import numpy as np
import pytz
import torch
from sklearn.utils import check_random_state

SEED = 42
IS_GPU_AVAILABLE = torch.cuda.is_available()

GST_TIMEZONE = pytz.timezone("Asia/Dubai")  # GST is UTC+4

TRAIN_DATA_PATH = "data/eventflow_train.csv"
TEST_DATA_PATH = "data/eventflow_test.csv"
TEST_LABELS_PATH = "data/eventflow_test_labels.csv"

TARGET_COL = "event_type"


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensures deterministic behavior in PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        check_random_state(seed)
    except Exception as exc:  # noqa: BLE001 - seeding must never crash a run
        print(f"sklearn random state warning: {exc}")

    print(f"✅ All seeds set to {seed}. Reproducibility mode: ON")


def resolve_thread_count(thread_count: int) -> int:
    """Map ``-1`` to the CPUs this process may run on.

    A library's own ``-1`` (CatBoost, torch) counts every core of the machine, which on a shared
    Slurm node is far more than the job's allocation and makes parallel array
    tasks fight over cores. The CPU affinity mask respects the allocation.
    """
    if thread_count != -1:
        return thread_count
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS / Windows
        return -1


def gpu_allocated() -> bool:
    """Whether a visible GPU is ours to use.

    Outside Slurm, anything visible is fair game. Inside a Slurm job, only
    GPUs requested with ``--gres`` count: this cluster does not hide the
    node's other GPUs, so a job without an allocation would otherwise borrow
    one that belongs to someone else's job.
    """
    if "SLURM_JOB_ID" not in os.environ:
        return True
    return os.environ.get("SLURM_GPUS_ON_NODE", "0") not in ("", "0")


def timestamp() -> str:
    return datetime.now(GST_TIMEZONE).strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    print(f"current time is: {timestamp()}")
