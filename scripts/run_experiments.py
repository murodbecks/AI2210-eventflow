"""Run EventFlow experiments defined in configs/experiments.yaml.

Every experiment becomes one wandb run (unless --no-wandb) and one row in the
results CSV, so the experiment log required by the project spec builds itself.

Usage:
    uv run python scripts/run_experiments.py --list
    uv run python scripts/run_experiments.py                    # all experiments
    uv run python scripts/run_experiments.py --only E1,E2       # subset
    uv run python scripts/run_experiments.py --tag rollout      # by tag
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
from eventflow.experiment import run_experiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_experiments")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "experiments.yaml"
DEFAULT_RESULTS = REPO_ROOT / "results" / "experiments.csv"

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


def build_configs(
    yaml_path: Path, smoke: bool, no_wandb: bool
) -> dict[str, ExperimentConfig]:
    with open(yaml_path) as handle:
        spec = yaml.safe_load(handle)

    defaults = spec.get("defaults", {})
    configs = {}
    for name, overrides in spec.get("experiments", {}).items():
        settings = deep_merge(defaults, overrides or {})
        if smoke:
            settings = deep_merge(settings, SMOKE_OVERRIDES)
        if no_wandb:
            settings["use_wandb"] = False
        settings["name"] = name

        features = FeatureConfig(**settings.pop("features", {}))
        configs[name] = ExperimentConfig(features=features, **settings)
    return configs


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


def append_results_csv(results: list, path: Path) -> None:
    rows = []
    for result in results:
        row = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "name": result.config.name,
            "log_loss": result.metrics["log_loss"],
            "log_loss_final": result.metrics.get("log_loss_final"),
            "constant_baseline": result.baselines.get("constant_marginal"),
            "n_val_rows": result.metrics.get("n"),
            "n_val_final": result.metrics.get("n_final"),
        }
        if result.rollout is not None:
            row |= {f"rollout/{k}": v for k, v in result.rollout["metrics"].items()}
        rows.append(row)
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False)
    logger.info("Appended %d rows to %s", len(rows), path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", help="Comma-separated experiment names")
    parser.add_argument("--tag", help="Run only experiments carrying this tag")
    parser.add_argument("--smoke", action="store_true", help="Fast sanity settings")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--list", action="store_true", help="List experiments and exit")
    args = parser.parse_args()

    configs = build_configs(args.config, args.smoke, args.no_wandb)
    if args.list:
        for name, cfg in configs.items():
            groups = "+".join(cfg.features.feature_groups)
            tags = ",".join(cfg.tags) or "-"
            rollout = "rollout" if cfg.rollout else "-"
            print(f"{name:22s} [{tags:10s}] rollout={rollout:7s} groups={groups}")
        return

    selected = select(configs, args.only, args.tag)
    if not selected:
        raise SystemExit("No experiments selected.")
    logger.info("Running %d experiment(s): %s", len(selected), ", ".join(selected))

    results = []
    for name, config in selected.items():
        logger.info("=== %s ===", name)
        results.append(run_experiment(config))

    from eventflow.experiment import results_table

    print("\n=== Results ===")
    print(results_table(results).to_string())
    append_results_csv(results, args.results)


if __name__ == "__main__":
    main()
