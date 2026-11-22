"""Fast tests for run naming, run records, the paired summary, the
version-aware feature cache and Slurm task indexing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eventflow import features as features_module
from eventflow.config import ExperimentConfig, FeatureConfig
from eventflow.experiment import ExperimentResult
from eventflow.models.catboost_model import (
    gpu_allocated,
    resolve_task_type,
    resolve_thread_count,
)
from eventflow.tracking import (
    config_fingerprint,
    group_name,
    load_run_records,
    make_run_id,
    run_name,
    summarize_runs,
    write_run_record,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from run_experiments import make_tasks


def fake_result(
    name: str,
    seed: int,
    loss: float,
    baseline: str | None = "base",
    model: dict | None = None,
    **context,
) -> ExperimentResult:
    config = ExperimentConfig(
        name=name, seed=seed, baseline=baseline, model=model or {}, use_wandb=False
    )
    return ExperimentResult(
        config=config,
        metrics={
            "log_loss_test_like": loss,
            "log_loss": loss + 0.1,
            "best_iteration": np.int64(99),
            "per_class_cost": {"A": 0.5},
        },
        classes=["A", "B"],
        run_id=make_run_id(),
        context={
            "features_version": 2,
            "timestamp": "2026-11-22T10:00:00+04:00",
            "author": "tester",
            "git_commit": "abc1234",
            "git_dirty": False,
        }
        | context,
        baselines={"constant_marginal": 2.2},
    )


def test_names_group_by_experiment_and_feature_version():
    assert group_name("E5-full", 2) == "E5-full@fv2"
    assert run_name("E5-full", 42, 2) == "E5-full@fv2-s42"
    assert len({make_run_id() for _ in range(50)}) == 50


def test_record_round_trip(tmp_path):
    path = write_run_record(fake_result("X2", 42, 1.45), tmp_path)
    assert path.name.startswith("X2@fv2-s42-")
    runs = load_run_records(tmp_path)
    row = runs.iloc[0]
    assert row["experiment"] == "X2"
    assert row["group"] == "X2@fv2"
    assert row["seed"] == 42
    assert row["log_loss_test_like"] == pytest.approx(1.45)
    assert row["best_iteration"] == 99
    assert row["baseline/constant_marginal"] == pytest.approx(2.2)
    assert row["git_commit"] == "abc1234"


def test_summary_paired_delta_latest_seed_and_versions(tmp_path):
    base = [1.50, 1.51, 1.53]
    ours = [1.48, 1.50, 1.50]
    for seed, (b, o) in enumerate(zip(base, ours, strict=True), start=42):
        write_run_record(fake_result("base", seed, b, baseline="base"), tmp_path)
        write_run_record(fake_result("new", seed, o), tmp_path)
    # A rerun of one seed replaces the older run of that seed...
    write_run_record(
        fake_result("new", 44, 1.49, timestamp="2026-11-23T00:00:00+04:00"), tmp_path
    )
    # ...and a different feature version never pairs with fv2.
    write_run_record(fake_result("new", 45, 9.0, features_version=1), tmp_path)

    summary = summarize_runs(load_run_records(tmp_path)).set_index(
        ["experiment", "features_version"]
    )
    new = summary.loc[("new", 2)]
    deltas = np.array([1.48, 1.50, 1.49]) - np.array(base)
    assert new["n_seeds"] == 3
    assert new["n_paired"] == 3
    assert new["delta_mean"] == pytest.approx(deltas.mean())
    assert new["delta_std"] == pytest.approx(deltas.std(ddof=1))
    assert summary.loc[("base", 2), "n_paired"] == 0  # its own baseline
    assert summary.loc[("new", 1), "n_paired"] == 0  # no fv1 baseline runs


def test_feature_cache_key_includes_features_version(
    tmp_path, monkeypatch, synth_factory
):
    df = synth_factory(seed=1)
    config = FeatureConfig(
        feature_groups=("last_events",), cache_dir=str(tmp_path), use_cache=True
    )
    features_module.build_features_cached(df, config)
    monkeypatch.setattr(features_module, "FEATURES_VERSION", 999)
    features_module.build_features_cached(df, config)
    names = sorted(p.name for p in tmp_path.glob("*.pkl"))
    assert len(names) == 2
    assert any(name.startswith("features_v999_") for name in names)
    assert not list(tmp_path.glob("*.tmp"))


def test_slurm_task_order_is_experiment_major():
    tasks = make_tasks({"E5": None, "X2": None}, [42, 43])
    assert tasks == [("E5", 42), ("E5", 43), ("X2", 42), ("X2", 43)]


def test_thread_count_respects_cpu_allocation():
    assert resolve_thread_count(4) == 4
    resolved = resolve_thread_count(-1)
    assert resolved == -1 or resolved >= 1


def test_empty_summary_is_safe():
    assert summarize_runs(pd.DataFrame()).empty


def test_config_fingerprint_ignores_identity_but_not_settings():
    base = ExperimentConfig(name="a", seed=1, tags=("x",), use_wandb=True)
    same = ExperimentConfig(name="b", seed=2, baseline="z", use_wandb=False)
    deeper = ExperimentConfig(name="a", model={"depth": 8})
    fewer = ExperimentConfig(
        name="a", features=FeatureConfig(feature_groups=("last_events",))
    )
    fp = config_fingerprint(base.to_dict())
    assert fp == config_fingerprint(same.to_dict())
    assert fp != config_fingerprint(deeper.to_dict())
    assert fp != config_fingerprint(fewer.to_dict())


def test_summary_excludes_runs_of_an_older_definition(tmp_path):
    # Old definition of "new" (depth 6), then the YAML changed it (depth 8).
    for seed in (42, 43):
        write_run_record(fake_result("new", seed, 1.0, model={"depth": 6}), tmp_path)
    write_run_record(
        fake_result(
            "new", 42, 2.0, model={"depth": 8}, timestamp="2026-11-23T00:00:00+04:00"
        ),
        tmp_path,
    )
    row = summarize_runs(load_run_records(tmp_path)).iloc[0]
    assert row["n_seeds"] == 1
    assert row["mean"] == pytest.approx(2.0)
    assert row["stale_runs"] == 2


def test_no_gpu_inside_slurm_without_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.delenv("SLURM_GPUS_ON_NODE", raising=False)
    assert not gpu_allocated()
    assert resolve_task_type("auto") == "CPU"
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "1")
    assert gpu_allocated()
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    assert gpu_allocated()
