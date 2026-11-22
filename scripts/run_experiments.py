"""Run EventFlow experiments defined in configs/experiments.yaml.

Every experiment runs once per seed (default: the YAML's top-level ``seeds``,
3 seeds). Each seed changes the validation split, the early-stopping subset
and the model seed. Each (experiment, seed) pair is one *task*; every task

- becomes one wandb run ``<experiment>@fv<version>-s<seed>`` in group
  ``<experiment>@fv<version>`` of the shared team project (unless --no-wandb),
- writes one record ``results/runs/<run name>-<run id>.json`` with metrics,
  config and provenance (git commit, dirty flag, author, host, Slurm ids).

Compare experiments with ``scripts/summarize.py``, which aggregates all
records (mean ± std, paired delta vs each experiment's ``baseline``).

Usage:
    uv run python scripts/run_experiments.py --list
    uv run python scripts/run_experiments.py                    # all experiments
    uv run python scripts/run_experiments.py --only E1,E2       # subset
    uv run python scripts/run_experiments.py --tag rollout      # by tag
    uv run python scripts/run_experiments.py --seeds 42         # one seed only
    uv run python scripts/run_experiments.py --smoke --only E1  # quick sanity run

    # Slurm array support (see scripts/slurm/submit_experiments.sh):
    uv run python scripts/run_experiments.py --only E5-full,E6-rows-since --count-tasks
    uv run python scripts/run_experiments.py --only E5-full,E6-rows-since --task-index 3

--smoke shrinks every experiment (subsample, fewer iterations, wandb off) so
the full pipeline can be verified in minutes; feature-group definitions are
kept so the smoke run exercises the same code paths. Smoke runs write no
records, so they never mix with real results.
"""

import argparse
import copy
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import (
    ExperimentResult,
    model_family,
    results_table,
    run_experiment,
    summarize_seeds,
)
from eventflow.features import FEATURES_VERSION
from eventflow.tracking import RUNS_DIR, write_run_record
from eventflow.utils import SEED, TRAIN_DATA_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_experiments")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments.yaml"

SMOKE_OVERRIDES = {
    "sequence_subsample": 300,
    "n_val_sequences": 40,
    "stride": 1,
    "use_wandb": False,
    "rollout": {"horizon": 10, "n_samples": 3, "max_prefixes": 20},
}
# Smoke model settings per model family (see experiment.MODEL_REGISTRY).
SMOKE_MODEL_OVERRIDES = {
    "catboost": {"iterations": 150, "learning_rate": 0.1},
    "rnn": {"max_epochs": 2, "hidden_size": 32},
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge dicts; `override` wins on scalar conflicts."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_spec(yaml_path: Path) -> dict:
    with open(yaml_path) as handle:
        return yaml.safe_load(handle)


def build_configs(
    yaml_path: Path, smoke: bool, no_wandb: bool
) -> dict[str, ExperimentConfig]:
    spec = load_spec(yaml_path)
    defaults = spec.get("defaults", {})
    model_defaults = spec.get("model_defaults", {})
    configs = {}
    for name, overrides in spec.get("experiments", {}).items():
        settings = deep_merge(defaults, overrides or {})
        # Model params: the family's defaults, then the experiment's own.
        family = model_family(settings.get("model_name", "catboost"))
        settings["model"] = deep_merge(
            model_defaults.get(family, {}), settings.get("model") or {}
        )
        has_rollout = bool(settings.get("rollout"))
        if smoke:
            settings = deep_merge(settings, SMOKE_OVERRIDES)
            settings["model"] = deep_merge(
                settings["model"], SMOKE_MODEL_OVERRIDES.get(family, {})
            )
            # Smoke rollout settings only shrink experiments that roll out.
            if not has_rollout:
                settings["rollout"] = None
        if no_wandb:
            settings["use_wandb"] = False
        settings["name"] = name

        features = FeatureConfig(**settings.pop("features", {}))
        configs[name] = ExperimentConfig(features=features, **settings)
    return configs


def resolve_seeds(yaml_path: Path, cli_seeds: str | None) -> list[int]:
    if cli_seeds:
        return [int(s) for s in cli_seeds.split(",")]
    return [int(s) for s in load_spec(yaml_path).get("seeds", [SEED])]


def select(configs: dict, only: str | None, tag: str | None) -> dict:
    selected = configs
    if only:
        wanted = [name.strip() for name in only.split(",")]
        unknown = [name for name in wanted if name not in configs]
        if unknown:
            raise SystemExit(f"Unknown experiment names: {unknown}. Use --list.")
        selected = {name: configs[name] for name in wanted}
    if tag:
        selected = {name: cfg for name, cfg in selected.items() if tag in cfg.tags}
    return selected


def make_tasks(selected: dict, seeds: list[int]) -> list[tuple[str, int]]:
    """Every (experiment, seed) pair, experiment-major (array task order)."""
    return [(name, seed) for name in selected for seed in seeds]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", help="Comma-separated experiment names")
    parser.add_argument("--tag", help="Run only experiments carrying this tag")
    parser.add_argument("--seeds", help="Comma-separated seeds (default: YAML seeds)")
    parser.add_argument("--smoke", action="store_true", help="Fast sanity settings")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="Where run records go"
    )
    parser.add_argument("--list", action="store_true", help="List experiments and exit")
    parser.add_argument(
        "--count-tasks",
        action="store_true",
        help="Print the number of (experiment, seed) tasks and exit",
    )
    parser.add_argument(
        "--task-index",
        type=int,
        help="Run only the i-th (experiment, seed) task (0-based; Slurm arrays)",
    )
    args = parser.parse_args()

    configs = build_configs(args.config, args.smoke, args.no_wandb)
    seeds = resolve_seeds(args.config, args.seeds)
    if args.list:
        print(f"seeds: {seeds}   features version: fv{FEATURES_VERSION}")
        for name, cfg in configs.items():
            groups = "+".join(cfg.features.feature_groups)
            tags = ",".join(cfg.tags) or "-"
            rollout = "rollout" if cfg.rollout else "-"
            baseline = cfg.baseline if cfg.baseline not in (None, name) else "-"
            print(
                f"{name:22s} {cfg.model_name:8s} [{tags:10s}] vs={baseline:10s} "
                f"rollout={rollout:7s} groups={groups}"
            )
        return

    selected = select(configs, args.only, args.tag)
    if not selected:
        raise SystemExit("No experiments selected.")
    tasks = make_tasks(selected, seeds)
    if args.count_tasks:
        print(len(tasks))
        return
    if args.task_index is not None:
        if not 0 <= args.task_index < len(tasks):
            raise SystemExit(
                f"--task-index {args.task_index} out of range (0..{len(tasks) - 1})"
            )
        tasks = [tasks[args.task_index]]
    logger.info(
        "%d task(s) at fv%d: %s",
        len(tasks),
        FEATURES_VERSION,
        ", ".join(f"{name}/s{seed}" for name, seed in tasks),
    )
    if args.smoke:
        logger.info("Smoke mode: no run records are written.")

    df = pd.read_csv(REPO_ROOT / TRAIN_DATA_PATH)
    results: list[ExperimentResult] = []
    for name, seed in tasks:
        logger.info("=== %s seed=%d ===", name, seed)
        result = run_experiment(replace(selected[name], seed=seed), df=df)
        if not args.smoke:
            path = write_run_record(result, args.runs_dir)
            logger.info("Record: %s", path)
        results.append(result)

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== Runs ===")
        print(results_table(results).round(4).to_string())
        if len(results) > 1:
            print(f"\n=== Mean ± std over seeds {seeds} (this invocation) ===")
            print(summarize_seeds(results).round(4).to_string())
    if not args.smoke:
        print("\nCompare against all records: uv run python scripts/summarize.py")


if __name__ == "__main__":
    main()
