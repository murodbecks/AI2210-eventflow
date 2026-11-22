"""Run identity, provenance and result records for experiments.

Naming
------
- wandb project: ``bayesed-AI2210-eventflow/eventflow`` (shared team project;
  override with ``WANDB_ENTITY`` / ``WANDB_PROJECT``)
- group:  ``<experiment>@fv<FEATURES_VERSION>``, e.g. ``X2-rows-since@fv2``
- run:    ``<group>-s<seed>``, e.g. ``X2-rows-since@fv2-s42``
- run id: 8 random hex characters (the wandb id and the record file suffix)

Grouping by experiment + feature version, never by "batch", means every seed
of an experiment lands in one wandb group no matter when, where (laptop,
Slurm array task) or by whom it ran, while numbers produced by different
feature code (see :data:`eventflow.features.FEATURES_VERSION`) stay apart.

Records
-------
Every real (non-smoke) run from ``scripts/run_experiments.py`` writes
``results/runs/<run name>-<run id>.json`` with its config, metrics,
baselines and provenance (git commit + dirty flag, author, host, Slurm ids).
One file per run, so branches never conflict on a shared CSV and a run
without network still leaves its result behind. :func:`load_run_records` and
:func:`summarize_runs` turn the records into the comparison table
(``scripts/summarize.py``); wandb is for dashboards and plots.

Config guard
------------
Each record stores ``config_fp``, a hash of every setting that affects the
result (features, framing, model parameters, ...; not the seed, tags or
logging switches). An experiment *name* can be redefined in the YAML (e.g.
when ``defaults`` change), so :func:`summarize_runs` only aggregates runs
that match the experiment's *latest* definition and counts the rest as
``stale_runs`` instead of silently averaging different configs together.
"""

import getpass
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.features import FEATURES_VERSION
from eventflow.utils import GST_TIMEZONE

WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "bayesed-AI2210-eventflow")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "eventflow")

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "results" / "runs"

# Identity and provenance columns of a flattened record, in display order.
RECORD_COLUMNS: tuple[str, ...] = (
    "run_id",
    "run_name",
    "group",
    "experiment",
    "seed",
    "baseline",
    "features_version",
    "config_fp",
    "timestamp",
    "author",
    "git_commit",
    "git_branch",
    "git_dirty",
    "host",
    "slurm_job_id",
    "slurm_array_task_id",
)


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


def make_run_id() -> str:
    """Short random run id (8 hex chars; a valid wandb run id)."""
    return secrets.token_hex(4)


def group_name(experiment: str, features_version: int = FEATURES_VERSION) -> str:
    """wandb group shared by every seed of ``experiment`` at a feature version."""
    return f"{experiment}@fv{features_version}"


def run_name(
    experiment: str, seed: int, features_version: int = FEATURES_VERSION
) -> str:
    """Human-readable run name: the group plus the seed."""
    return f"{group_name(experiment, features_version)}-s{seed}"


# Settings that never change a run's numbers (identity, logging, caching).
# Everything else in ExperimentConfig is part of the config fingerprint.
FINGERPRINT_IGNORED = frozenset(
    {
        "name",
        "seed",
        "group",
        "baseline",
        "tags",
        "use_wandb",
        "save_model",
        "model_dir",
    }
)
FINGERPRINT_IGNORED_FEATURES = frozenset({"use_cache", "cache_dir", "event_classes"})


def config_fingerprint(config: dict) -> str:
    """Short hash of the result-affecting part of ``ExperimentConfig.to_dict()``.

    Two runs with equal fingerprints (and feature version) ran the same
    experiment definition; only their seed may differ.
    """
    relevant = {k: v for k, v in config.items() if k not in FINGERPRINT_IGNORED}
    features = relevant.get("features") or {}
    relevant["features"] = {
        k: v for k, v in features.items() if k not in FINGERPRINT_IGNORED_FEATURES
    }
    canonical = json.dumps(relevant, sort_keys=True, default=list)
    return hashlib.sha1(canonical.encode()).hexdigest()[:10]


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def git_info() -> dict:
    """Commit, branch and whether tracked files had uncommitted changes."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }


def author() -> str:
    """Who ran it: ``EVENTFLOW_AUTHOR``, else git ``user.name``, else the OS user."""
    name = os.environ.get("EVENTFLOW_AUTHOR") or _git("config", "user.name")
    name = name or getpass.getuser()
    return re.sub(r"[^a-z0-9_.-]+", "-", name.strip().lower()).strip("-")


def run_context() -> dict:
    """Everything needed to trace a number back to code, person and machine."""
    return {
        "features_version": FEATURES_VERSION,
        "timestamp": datetime.now(GST_TIMEZONE).isoformat(timespec="seconds"),
        "author": author(),
        **git_info(),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


def _is_scalar(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _to_builtin(value):
    """JSON fallback for numpy scalars and arrays."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


def run_record(result) -> dict:
    """JSON-ready record of one finished :class:`ExperimentResult`."""
    config = result.config
    context = result.context or run_context()
    version = context.get("features_version", FEATURES_VERSION)
    metrics = {k: v for k, v in result.metrics.items() if _is_scalar(v)}
    record = {
        "run_id": result.run_id,
        "run_name": run_name(config.name, config.seed, version),
        "group": config.group or group_name(config.name, version),
        "experiment": config.name,
        "seed": config.seed,
        "baseline": config.baseline,
        "config_fp": config_fingerprint(config.to_dict()),
        **context,
        "metrics": metrics,
        "per_class_cost": dict(result.metrics.get("per_class_cost") or {}),
        "baselines": dict(result.baselines),
        "rollout": (result.rollout or {}).get("metrics"),
        "config": config.to_dict(),
    }
    return record


def write_run_record(result, runs_dir: Path = RUNS_DIR) -> Path:
    """Write ``<runs_dir>/<run name>-<run id>.json`` and return its path."""
    record = run_record(result)
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{record['run_name']}-{record['run_id']}.json"
    path.write_text(json.dumps(record, indent=2, default=_to_builtin) + "\n")
    return path


def flatten_record(record: dict) -> dict:
    """One flat row: identity columns + metrics + ``baseline/*`` + ``rollout/*``."""
    row = {key: record.get(key) for key in RECORD_COLUMNS}
    if row["config_fp"] is None and record.get("config"):
        row["config_fp"] = config_fingerprint(record["config"])
    row |= record.get("metrics") or {}
    row |= {f"baseline/{k}": v for k, v in (record.get("baselines") or {}).items()}
    row |= {f"rollout/{k}": v for k, v in (record.get("rollout") or {}).items()}
    return row


def load_run_records(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    """All run records under ``runs_dir`` as one flat DataFrame (oldest first)."""
    rows = [
        flatten_record(json.loads(path.read_text()))
        for path in sorted(Path(runs_dir).glob("*.json"))
    ]
    if not rows:
        return pd.DataFrame(columns=list(RECORD_COLUMNS))
    frame = pd.DataFrame(rows)
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def latest_per_seed(runs: pd.DataFrame) -> pd.DataFrame:
    """Keep the most recent run of each (experiment, feature version, seed)."""
    ordered = runs.sort_values("timestamp", kind="stable")
    keys = ["experiment", "features_version", "seed"]
    return ordered.drop_duplicates(keys, keep="last").reset_index(drop=True)


def current_definitions(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Keep runs matching each experiment's latest definition (config guard).

    Per (experiment, feature version), the ``config_fp`` of the most recent
    run defines the experiment; older runs with another fingerprint were made
    with a different definition under the same name. Returns the kept runs
    and the number of stale runs per (experiment, feature version).
    """
    keys = ["experiment", "features_version"]
    ordered = runs.sort_values("timestamp", kind="stable")
    current = ordered.groupby(keys)["config_fp"].transform("last")
    is_current = ordered["config_fp"].eq(current)
    stale = (~is_current).groupby([ordered[k] for k in keys]).sum()
    return ordered[is_current].reset_index(drop=True), stale


def summarize_runs(
    runs: pd.DataFrame, metric: str = "log_loss_test_like"
) -> pd.DataFrame:
    """Mean ± std of ``metric`` per experiment, plus the paired delta vs baseline.

    Only runs matching the experiment's latest definition count (see
    :func:`current_definitions`), and repeated runs of one (experiment,
    feature version, seed) count once (the latest). ``delta_*`` is ``experiment - baseline`` over the seeds both
    have, at the same feature version: the same seed gives the same
    validation split, so this paired difference removes most of the
    split-to-split noise that ``std`` shows. Negative delta = better (lower
    Log Loss). Rows are sorted best-first within each feature version.
    """
    columns = [
        "experiment",
        "features_version",
        "n_seeds",
        "mean",
        "std",
        "baseline",
        "n_paired",
        "delta_mean",
        "delta_std",
        "dirty_runs",
        "stale_runs",
        "commits",
    ]
    if runs.empty or metric not in runs.columns:
        return pd.DataFrame(columns=columns)

    runs, stale = current_definitions(runs.dropna(subset=[metric]))
    runs = latest_per_seed(runs)
    by_key = {
        key: frame.set_index("seed")[metric]
        for key, frame in runs.groupby(["experiment", "features_version"])
    }
    rows = []
    for (experiment, version), frame in runs.groupby(
        ["experiment", "features_version"]
    ):
        values = frame[metric]
        baselines = frame["baseline"].dropna()
        baseline = baselines.iloc[-1] if len(baselines) else None
        row = {
            "experiment": experiment,
            "features_version": version,
            "n_seeds": len(values),
            "mean": values.mean(),
            "std": values.std(ddof=1) if len(values) > 1 else np.nan,
            "baseline": baseline,
            "n_paired": 0,
            "delta_mean": np.nan,
            "delta_std": np.nan,
            "dirty_runs": int(frame["git_dirty"].eq(True).sum()),
            "stale_runs": int(stale.get((experiment, version), 0)),
            "commits": ",".join(sorted(frame["git_commit"].dropna().unique())),
        }
        reference = by_key.get((baseline, version))
        if baseline and baseline != experiment and reference is not None:
            ours = frame.set_index("seed")[metric]
            deltas = (ours - reference).dropna()
            row["n_paired"] = len(deltas)
            if len(deltas):
                row["delta_mean"] = deltas.mean()
                row["delta_std"] = deltas.std(ddof=1) if len(deltas) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows, columns=columns)
    return summary.sort_values(["features_version", "mean"]).reset_index(drop=True)
