"""Run EventFlow experiments defined in configs/experiments.yaml.

Every experiment runs once per seed (default: the YAML's top-level ``seeds``,
3 seeds). Each seed changes the validation split, the early-stopping subset
and the model seed. Every run becomes one wandb run (unless --no-wandb), with
the seeds of an experiment sharing a wandb group, and one row in the results
CSV. A mean ± std summary per experiment is printed and appended to the
summary CSV, so the experiment log required by the project spec builds itself.

Usage:
    uv run python scripts/run_experiments.py --list
    uv run python scripts/run_experiments.py                    # all experiments
    uv run python scripts/run_experiments.py --only E1,E2       # subset
    uv run python scripts/run_experiments.py --tag rollout      # by tag
    uv run python scripts/run_experiments.py --seeds 42         # one seed only
    uv run python scripts/run_experiments.py --smoke --only E1  # quick sanity run

--smoke shrinks every experiment (subsample, fewer iterations, wandb off) so
the full pipeline can be verified in minutes; feature-group definitions are
kept so the smoke run exercises the same code paths.
"""

import argparse
import copy
import datetime
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import (
    ExperimentResult,
    make_run_id,
    results_table,
    run_seeds,
    summarize_seeds,
)
from eventflow.utils import SEED, TRAIN_DATA_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_experiments")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments.yaml"
DEFAULT_RESULTS = REPO_ROOT / "results" / "experiments.csv"
DEFAULT_SUMMARY = REPO_ROOT / "results" / "experiments_summary.csv"

SMOKE_OVERRIDES = {
    "sequence_subsample": 300,
    "n_val_sequences": 40,
    "stride": 1,
    "model": {"iterations": 150, "learning_rate": 0.1},
    "use_wandb": False,
    "rollout": {"horizon": 10, "n_samples": 3, "max_prefixes": 20},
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
    configs = {}
    for name, overrides in spec.get("experiments", {}).items():
        settings = deep_merge(defaults, overrides or {})
        has_rollout = bool(settings.get("rollout"))
        if smoke:
            settings = deep_merge(settings, SMOKE_OVERRIDES)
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


def _append_csv(frame: pd.DataFrame, path: Path, leading: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    # Keep identifying columns first even for CSVs created before they existed.
    leading = [c for c in leading if c in frame.columns]
    frame = frame[leading + [c for c in frame.columns if c not in leading]]
    frame.to_csv(path, index=False)


def append_results_csv(
    results: list[ExperimentResult], path: Path, batch_id: str
) -> None:
    now = datetime.datetime.now().isoformat(timespec="seconds")
    rows = []
    for result in results:
        metrics, baselines = result.metrics, result.baselines
        row = {
            "timestamp": now,
            "run_id": result.run_id,
            "batch_id": batch_id,
            "name": result.config.name,
            "seed": result.config.seed,
            "log_loss_test_like": metrics.get("log_loss_test_like"),
            "log_loss_test_like_calibrated": metrics.get(
                "log_loss_test_like_calibrated"
            ),
            "log_loss_final": metrics.get("log_loss_final"),
            "log_loss_final_calibrated": metrics.get("log_loss_final_calibrated"),
            "log_loss": metrics["log_loss"],
            "log_loss_calibrated": metrics.get("log_loss_calibrated"),
            "temperature": metrics.get("temperature"),
            "best_iteration": metrics.get("best_iteration"),
            "constant_baseline": baselines.get("constant_marginal"),
            "constant_baseline_test_like": baselines.get("constant_marginal_test_like"),
            "previous_event_baseline": baselines.get("previous_event"),
            "previous_event_baseline_test_like": baselines.get(
                "previous_event_test_like"
            ),
            "n_val_rows": metrics.get("n"),
            "n_val_final": metrics.get("n_final"),
            "n_val_test_like": metrics.get("n_test_like"),
        }
        if result.rollout is not None:
            row |= {f"rollout/{k}": v for k, v in result.rollout["metrics"].items()}
        rows.append(row)
    _append_csv(
        pd.DataFrame(rows), path, ["timestamp", "run_id", "batch_id", "name", "seed"]
    )
    logger.info("Appended %d rows to %s", len(rows), path)


def append_summary_csv(summary: pd.DataFrame, path: Path, batch_id: str) -> None:
    frame = summary.reset_index()
    frame.insert(0, "batch_id", batch_id)
    frame.insert(0, "timestamp", datetime.datetime.now().isoformat(timespec="seconds"))
    _append_csv(frame, path, ["timestamp", "batch_id", "name", "n_seeds"])
    logger.info("Appended %d summary rows to %s", len(frame), path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", help="Comma-separated experiment names")
    parser.add_argument("--tag", help="Run only experiments carrying this tag")
    parser.add_argument("--seeds", help="Comma-separated seeds (default: YAML seeds)")
    parser.add_argument("--smoke", action="store_true", help="Fast sanity settings")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--list", action="store_true", help="List experiments and exit")
    args = parser.parse_args()

    configs = build_configs(args.config, args.smoke, args.no_wandb)
    seeds = resolve_seeds(args.config, args.seeds)
    if args.list:
        print(f"seeds: {seeds}")
        for name, cfg in configs.items():
            groups = "+".join(cfg.features.feature_groups)
            tags = ",".join(cfg.tags) or "-"
            rollout = "rollout" if cfg.rollout else "-"
            print(f"{name:22s} [{tags:10s}] rollout={rollout:7s} groups={groups}")
        return

    selected = select(configs, args.only, args.tag)
    if not selected:
        raise SystemExit("No experiments selected.")
    batch_id = make_run_id()
    logger.info(
        "Batch %s: %d experiment(s) x seeds %s: %s",
        batch_id,
        len(selected),
        seeds,
        ", ".join(selected),
    )

    df = pd.read_csv(REPO_ROOT / TRAIN_DATA_PATH)
    results: list[ExperimentResult] = []
    for name, config in selected.items():
        logger.info("=== %s ===", name)
        results.extend(run_seeds(config, seeds, df=df, group=f"{name}-{batch_id}"))

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== Runs ===")
        print(results_table(results).round(4).to_string())
        summary = summarize_seeds(results)
        print(f"\n=== Mean ± std over seeds {seeds} ===")
        print(summary.round(4).to_string())
    append_results_csv(results, args.results, batch_id)
    append_summary_csv(summary, args.summary, batch_id)


if __name__ == "__main__":
    main()
