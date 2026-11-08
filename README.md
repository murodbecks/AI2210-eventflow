# AI2210-eventflow

*EventFlow* is a task of modeling future events from timestamped operational histories in a collection of simulated systems. It is done as a `group project` in `AI2210 - Deep Learning & Neural Networks` course at MBZUAI.

More info can be found in [the project description](assets/project_description.pdf).

## Setup and installation

We use `uv` to manage the Python environment and dependencies. If you don't have it yet, [install](https://docs.astral.sh/uv/getting-started/installation/) it first.

1. **Clone the repository:**
   ```bash
   git clone git@github.com:murodbecks/AI2210-eventflow.git
   cd AI2210-eventflow
   ```

2. Download [the dataset](https://mbzuaiac-my.sharepoint.com/:f:/g/personal/konstantinos_d_mbzuai_ac_ae/IgB4mx6Va357R4ltIqNVgh-yARcp6xpI5hp_QqfvKQUez8M?e=ScFaPl) to `data/` directory.

3. **Sync the environment:**
   This creates `.venv`, installs all locked dependencies (including the dev tools), and installs the `eventflow` package itself in editable mode.
   ```bash
   uv sync
   ```

4. **Run things:**
   Prefix commands with `uv run` to use the project environment — no need to activate anything manually:
   ```bash
   uv run python scripts/your_script.py
   uv run jupyter lab
   ```
   If you prefer activating the venv the classic way: `source .venv/bin/activate`.

### Day-to-day uv commands

- Add a dependency: `uv add <package>`
- Add a dev-only dependency: `uv add --dev <package>`
- Update everything to the latest allowed versions: `uv sync --upgrade`
- Lint/format: `uv run ruff check .` / `uv run ruff format .`

## GPU

CatBoost and torch both run on GPU here by default — no flags needed.

- **CatBoost** defaults to `task_type="auto"`: it trains on GPU when CatBoost
  can see a CUDA device and silently falls back to CPU otherwise (e.g. on a
  login node). The resolved device is printed in each experiment's log line
  (`[GPU]`/`[CPU]`) and stored on `model.task_type_resolved_`. You can force
  either device through a config: `model: {task_type: "CPU"}`.
- **torch**: the shared lock installs the default PyPI build (CUDA 13). The
  cluster driver only supports CUDA 12.8 and cannot run cu13 wheels, so this
  machine keeps a **local** cu126 torch outside the lock — see
  `scripts/local-sync.sh` (git-ignored, machine-local). It syncs every locked
  dependency except torch/triton and (re)installs
  `torch==2.14.1+cu126` from the PyTorch cu126 index whenever it goes missing:

  ```bash
  uv sync --inexact --no-install-package torch --no-install-package triton
  uv pip install torch==2.14.1 triton==3.8.0 --index-url https://download.pytorch.org/whl/cu126
  export UV_NO_SYNC=1   # stop `uv run` auto-sync from reverting the local torch
  ```

  Use the script instead of bare `uv sync` on this machine.

## Repository layout

```
eventflow/            # the Python package
  config.py           #   ExperimentConfig / FeatureConfig — every knob in one object
  features.py         #   causal feature groups (window shares, streaks, time-since-last, …)
  framing.py          #   transition rows: features at t → target event_type[t+1]
  validation.py       #   group split by sequence_id, Log Loss (overall/final/test-like/per-class), error analysis
  calibration.py      #   temperature scaling of predicted probabilities
  models/             #   NextEventModel interface + CatBoost implementation
  forecasting.py      #   recursive multi-step rollout + generative diagnostics
  experiment.py       #   run_experiment(config) → metrics → wandb; run_seeds / summarize_seeds
  final.py            #   refit on all training data, predict test prefixes, evaluate
notebooks/            # EDA notebooks
tests/                # pytest: fast unit tests + data contract tests
configs/experiments.yaml  # experiment definitions (defaults + named overrides)
scripts/run_experiments.py  # CLI driver for the YAML (3 seeds per experiment)
scripts/train_final.py      # final model + test predictions (+ --evaluate)
data/                 # dataset CSVs (git-ignored) + feature cache (data/cache/)
results/experiments.csv    # append-only per-run experiment log (commit this)
results/experiments_summary.csv  # mean ± std over seeds per experiment (commit this)
results/final.csv          # final test-set scores (commit this)
models/, results/predictions/  # saved models and test probabilities (git-ignored)
```

## Running experiments

Experiments are defined in [`configs/experiments.yaml`](configs/experiments.yaml):
shared `defaults` are deep-merged into each named experiment (feature ladder
`E*`, framing ablations `A*`, rollouts `R*`, hyperparameters `H*`). Each run
trains on all transition rows (respecting `min_position`/`stride`) with early
stopping on a 5% subset of training sequences, fits a calibration temperature
on that same subset, scores a held-out sequence group, optionally runs a
recursive rollout evaluation, and logs everything to the `eventflow` wandb
project plus one row in `results/experiments.csv`.

Every experiment runs once per seed in the YAML's `seeds` (3 by default). The
seed changes the validation split, the early-stopping subset and the model
seed. The seeds of one experiment share a wandb group, and a mean ± std summary
goes to `results/experiments_summary.csv`. Every run has a unique `run_id`
(wandb run id, CSV column) and every invocation a `batch_id`.

Validation metrics, all Log Loss:

- `log_loss_test_like` — rows whose history is as long as a test prefix
  (>= 90 observed events). **Use this for model selection**: it matches the
  test condition and has ~100x more rows than `log_loss_final`.
- `log_loss_final` — the last transition of each validation sequence only.
- `log_loss` — every position, including short early histories.
- `*_calibrated` — the same after temperature scaling.

Baselines (constant marginal, previous-event table) are reported on the same
rows. wandb also gets per-class costs, a confusion matrix, Log Loss by
position bucket, feature importance and `best_iteration`.

```bash
uv run python scripts/run_experiments.py --list              # show all experiments
uv run python scripts/run_experiments.py                     # run all (full scale, wandb on)
uv run python scripts/run_experiments.py --only E1-core,E5-full
uv run python scripts/run_experiments.py --tag rollout
uv run python scripts/run_experiments.py --smoke --only E1-core --no-wandb  # minutes-fast sanity run
```

Edit the YAML (or add new entries) to test preprocessing variants, hyperparameters,
or the rollout ablation (reduced event/time-only conditioning vs `sensor_dropout`).
Log Loss reference points from the spec: uniform ≈ 2.64, previous-event
transition table ≈ 1.81, template LR ≈ 1.75 — compare against
`log_loss_test_like` / `log_loss_final`.

### Final model and test set

```bash
uv run python scripts/train_final.py                        # E5-full → models/ + results/predictions/
uv run python scripts/train_final.py --experiment H1-depth8 # any YAML experiment
uv run python scripts/train_final.py --evaluate             # also score the test labels → results/final.csv
```

Stage A early-stops on 5% of the training sequences (picks the tree count and
the temperature); stage B refits on all 6,500 sequences with that tree count.
The test labels are read **only** with `--evaluate`: use it once on the model
you already chose on validation, never to compare candidates.

Feature builds are cached under `data/cache/` keyed by the feature config; delete
that directory after changing `features.py` itself. wandb runs degrade to
disabled mode automatically when no login is available.

## Tests

```bash
uv run pytest              # all tests
uv run pytest -m "not data"  # fast unit tests; no dataset required
uv run pytest -m data       # dataset contract tests; requires data/ CSVs
```

The data tests use only the train and unlabeled test CSVs, never the final test labels.

The fast unit tests include **future-mutation causality guards**: every feature
group is checked to produce identical features at position `t` no matter what
happens after `t` (or in other sequences) — the project's leakage insurance.

## Team Members
- Faiz Rizki Ramadhan
- Mohammed Ibrahim Awad 
- Abror Shopulatov
