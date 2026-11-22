"""Train the final model on all training sequences and predict the test set.

Uses one experiment from configs/experiments.yaml (default E5-full): stage A
early-stops on 5% of the training sequences to pick the iteration count
(CatBoost trees, RNN epochs), stage B refits on every training sequence for
that many iterations.
The model is saved to models/ and the test-prefix probabilities to
results/predictions/.

The test labels are only read with --evaluate. They are for final evaluation
only and never influence training or any setting.

Usage:
    uv run python scripts/train_final.py                         # E5-full, predict
    uv run python scripts/train_final.py --evaluate              # + test Log Loss
    uv run python scripts/train_final.py --experiment H1-depth8 --seed 43
"""

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_experiments import DEFAULT_CONFIG, build_configs

from eventflow.final import (
    evaluate_predictions,
    predict_sequences,
    previous_event_reference,
    train_final_model,
)
from eventflow.tracking import (
    WANDB_ENTITY,
    WANDB_PROJECT,
    group_name,
    make_run_id,
    run_context,
)
from eventflow.utils import SEED, TEST_DATA_PATH, TEST_LABELS_PATH, TRAIN_DATA_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_final")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FINAL_RESULTS = REPO_ROOT / "results" / "final.csv"


def _display_path(path: Path) -> str:
    """Repo-relative path when inside the repo (e.g. not on scratch), else absolute."""
    path = path.resolve()
    return (
        str(path.relative_to(REPO_ROOT))
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", default="E5-full")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--evaluate", action="store_true", help="Score test predictions (reads labels)"
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument(
        "--predictions-dir", type=Path, default=REPO_ROOT / "results" / "predictions"
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_FINAL_RESULTS)
    args = parser.parse_args()

    configs = build_configs(args.config, smoke=False, no_wandb=args.no_wandb)
    if args.experiment not in configs:
        raise SystemExit(f"Unknown experiment {args.experiment!r}; see --list.")
    config = replace(configs[args.experiment], seed=args.seed)
    run_id = make_run_id()
    context = run_context()
    group = group_name(config.name, context["features_version"])
    run_name = f"{group}-final-s{config.seed}"
    stem = f"{run_name}-{run_id}"
    logger.info("Final model %s (seed %d)", stem, config.seed)

    train_df = pd.read_csv(REPO_ROOT / TRAIN_DATA_PATH)
    final = train_final_model(config, train_df)
    logger.info("Refit on all sequences: %d iterations", final.n_iterations)

    model_path = final.model.save(
        args.model_dir / f"{stem}{final.model.file_suffix}",
        extra=final.metadata() | context | {"run_id": run_id},
    )
    logger.info("Saved model to %s", model_path)

    test_df = pd.read_csv(REPO_ROOT / TEST_DATA_PATH)
    proba = predict_sequences(final.model, final.feature_config, test_df)
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.predictions_dir / f"{stem}.csv"
    proba.reset_index().to_csv(predictions_path, index=False)
    logger.info("Wrote %d test predictions to %s", len(proba), predictions_path)

    if not args.evaluate:
        return

    labels = pd.read_csv(REPO_ROOT / TEST_LABELS_PATH)
    report = evaluate_predictions(proba, labels, final.classes)
    prev_event = previous_event_reference(train_df, test_df, labels)
    row = {
        "timestamp": context["timestamp"],
        "run_id": run_id,
        "name": config.name,
        "seed": config.seed,
        "features_version": context["features_version"],
        "git_commit": context["git_commit"],
        "git_dirty": context["git_dirty"],
        "author": context["author"],
        "test_log_loss": report["log_loss"],
        "previous_event_baseline": prev_event,
        "model_name": config.model_name,
        "n_iterations": final.n_iterations,
        "n_test": report["n"],
        "model_path": _display_path(model_path),
        "predictions_path": _display_path(predictions_path),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if args.results.exists():
        frame = pd.concat([pd.read_csv(args.results), frame], ignore_index=True)
    frame.to_csv(args.results, index=False)
    logger.info(
        "TEST log loss: %.4f (previous-event %.4f) -> %s",
        row["test_log_loss"],
        prev_event,
        args.results,
    )
    print(json.dumps(report["per_class_cost"], indent=2))

    if config.use_wandb:
        try:
            import wandb

            run = wandb.init(
                entity=WANDB_ENTITY,
                project=WANDB_PROJECT,
                id=run_id,
                name=run_name,
                group=group,
                job_type="final",
                config=config.to_dict()
                | final.metadata()
                | context
                | {"run_id": run_id},
                tags=["final", f"fv{context['features_version']}", context["author"]],
            )
            metrics = {
                k: v
                for k, v in row.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            metrics |= {
                f"per_class_cost/{k}": v for k, v in report["per_class_cost"].items()
            }
            run.log(metrics)
            run.summary.update(metrics)
            run.finish()
        except Exception as exc:  # never lose the result to a wandb failure  # noqa: BLE001
            logger.warning("wandb unavailable (%s); skipped logging.", exc)


if __name__ == "__main__":
    main()
