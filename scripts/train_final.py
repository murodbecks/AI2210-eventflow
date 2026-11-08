"""Train the final model on all training sequences and predict the test set.

Uses one experiment from configs/experiments.yaml (default E5-full): stage A
early-stops on 5% of the training sequences and fits the calibration
temperature, stage B refits on every training sequence with that many trees.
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
import datetime
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_experiments import DEFAULT_CONFIG, build_configs

from eventflow.experiment import WANDB_PROJECT, make_run_id
from eventflow.final import (
    evaluate_predictions,
    predict_sequences,
    previous_event_reference,
    train_final_model,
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
    stem = f"{config.name}-final-{run_id}"
    logger.info("Final model %s (seed %d)", stem, config.seed)

    train_df = pd.read_csv(REPO_ROOT / TRAIN_DATA_PATH)
    final = train_final_model(config, train_df)
    logger.info(
        "Refit on all sequences: %d trees, T=%.3f", final.n_trees, final.temperature
    )

    model_path = final.model.save(
        args.model_dir / f"{stem}.cbm", extra=final.metadata() | {"run_id": run_id}
    )
    logger.info("Saved model to %s", model_path)

    test_df = pd.read_csv(REPO_ROOT / TEST_DATA_PATH)
    proba = predict_sequences(
        final.model, final.feature_config, test_df, final.temperature
    )
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.predictions_dir / f"{stem}.csv"
    proba.reset_index().to_csv(predictions_path, index=False)
    logger.info("Wrote %d test predictions to %s", len(proba), predictions_path)

    if not args.evaluate:
        return

    labels = pd.read_csv(REPO_ROOT / TEST_LABELS_PATH)
    raw = predict_sequences(final.model, final.feature_config, test_df, 1.0)
    calibrated_report = evaluate_predictions(proba, labels, final.classes)
    raw_report = evaluate_predictions(raw, labels, final.classes)
    prev_event = previous_event_reference(train_df, test_df, labels)
    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "name": config.name,
        "seed": config.seed,
        "test_log_loss_calibrated": calibrated_report["log_loss"],
        "test_log_loss_raw": raw_report["log_loss"],
        "previous_event_baseline": prev_event,
        "temperature": final.temperature,
        "n_trees": final.n_trees,
        "n_test": calibrated_report["n"],
        "model_path": _display_path(model_path),
        "predictions_path": _display_path(predictions_path),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if args.results.exists():
        frame = pd.concat([pd.read_csv(args.results), frame], ignore_index=True)
    frame.to_csv(args.results, index=False)
    logger.info(
        "TEST log loss: %.4f calibrated, %.4f raw (previous-event %.4f) -> %s",
        row["test_log_loss_calibrated"],
        row["test_log_loss_raw"],
        prev_event,
        args.results,
    )
    print(json.dumps(calibrated_report["per_class_cost"], indent=2))

    if config.use_wandb:
        try:
            import wandb

            run = wandb.init(
                project=WANDB_PROJECT,
                id=run_id,
                name=stem,
                job_type="final",
                config=config.to_dict() | final.metadata() | {"run_id": run_id},
                tags=["final"],
            )
            metrics = {k: v for k, v in row.items() if isinstance(v, (int, float))}
            metrics |= {
                f"per_class_cost/{k}": v
                for k, v in calibrated_report["per_class_cost"].items()
            }
            run.log(metrics)
            run.summary.update(metrics)
            run.finish()
        except Exception as exc:  # never lose the result to a wandb failure  # noqa: BLE001
            logger.warning("wandb unavailable (%s); skipped logging.", exc)


if __name__ == "__main__":
    main()
