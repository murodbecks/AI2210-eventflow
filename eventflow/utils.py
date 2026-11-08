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
    except Exception as exc:
        print(f"sklearn random state warning: {exc}")

    print(f"✅ All seeds set to {seed}. Reproducibility mode: ON")


def timestamp() -> str:
    return datetime.now(GST_TIMEZONE).strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    print(f"current time is: {timestamp()}")
