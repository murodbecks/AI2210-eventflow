"""Compare experiments from the run records in results/runs/.

Aggregates every record (whoever ran it, wherever: laptop, Slurm array
task) into one table per experiment at a feature version:

- ``mean ± std`` of the metric over seeds (the latest run per seed counts),
- ``Δ vs baseline``: the paired per-seed difference to the experiment's
  ``baseline`` (same seed = same validation split, so most split noise
  cancels). Negative = better (lower Log Loss).
- ``dirty``: runs made with uncommitted changes (not reproducible from a
  commit; rerun before reporting them).
- ``stale``: runs made under an older definition of the same experiment name
  (different config fingerprint); they are excluded from the numbers.

Usage:
    uv run python scripts/summarize.py                          # current fv
    uv run python scripts/summarize.py --metric log_loss_final
    uv run python scripts/summarize.py --only E5-full,E6-rows-since
    uv run python scripts/summarize.py --all-versions
    uv run python scripts/summarize.py --runs                   # per-run rows

The printed table is also written to results/summary.csv (unless --no-write).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eventflow.features import FEATURES_VERSION
from eventflow.tracking import RUNS_DIR, load_run_records, summarize_runs

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "results" / "summary.csv"


def _pm(mean: float, std: float, digits: int = 4) -> str:
    if pd.isna(mean):
        return "-"
    return (
        f"{mean:.{digits}f}"
        if pd.isna(std)
        else f"{mean:.{digits}f} ± {std:.{digits}f}"
    )


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Human-readable view of :func:`summarize_runs` output."""
    return pd.DataFrame(
        {
            "experiment": summary["experiment"],
            "fv": summary["features_version"],
            "seeds": summary["n_seeds"],
            "mean ± std": [
                _pm(m, s) for m, s in zip(summary["mean"], summary["std"], strict=True)
            ],
            "baseline": [
                "-" if pd.isna(b) or b == e else b
                for b, e in zip(summary["baseline"], summary["experiment"], strict=True)
            ],
            "Δ vs baseline (paired)": [
                f"{_pm(m, s)} (n={n})" if n else "-"
                for m, s, n in zip(
                    summary["delta_mean"],
                    summary["delta_std"],
                    summary["n_paired"],
                    strict=True,
                )
            ],
            "dirty": summary["dirty_runs"],
            "stale": summary["stale_runs"],
            "commits": summary["commits"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--metric", default="log_loss_test_like")
    parser.add_argument("--only", help="Comma-separated experiment names")
    parser.add_argument(
        "--all-versions",
        action="store_true",
        help=f"Include every feature version (default: only fv{FEATURES_VERSION})",
    )
    parser.add_argument("--runs", action="store_true", help="Print per-run rows too")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    runs = load_run_records(args.runs_dir)
    if not args.all_versions and not runs.empty:
        runs = runs[runs["features_version"] == FEATURES_VERSION]
    if args.only:
        wanted = {name.strip() for name in args.only.split(",")}
        # Keep baselines of the selected experiments so deltas still compute.
        wanted |= set(runs.loc[runs["experiment"].isin(wanted), "baseline"].dropna())
        runs = runs[runs["experiment"].isin(wanted)]
    if runs.empty:
        raise SystemExit(f"No run records match in {args.runs_dir}.")

    summary = summarize_runs(runs, args.metric)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        if args.runs:
            columns = ["run_name", "run_id", "timestamp", "author", "git_commit"]
            columns += ["git_dirty", args.metric]
            print("=== Runs ===")
            print(runs[columns].to_string(index=False))
            print()
        print(f"=== {args.metric} (lower is better) ===")
        print(format_summary(summary).to_string(index=False))
    stale = summary[summary["stale_runs"] > 0]
    for _, row in stale.iterrows():
        print(
            f"note: {row['stale_runs']} run(s) of {row['experiment']}@fv"
            f"{row['features_version']} used an older definition and were excluded."
        )

    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        summary.insert(0, "metric", args.metric)
        summary.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
