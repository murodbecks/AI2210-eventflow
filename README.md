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
  validation.py       #   group split by sequence_id, Log Loss (overall/final/per-class)
  models/             #   NextEventModel interface + CatBoost implementation
  forecasting.py      #   recursive multi-step rollout + generative diagnostics
  experiment.py       #   run_experiment(config) → metrics → wandb
notebooks/            # EDA notebooks
tests/                # pytest: fast unit tests + data contract tests
configs/experiments.yaml  # experiment definitions (defaults + named overrides)
scripts/run_experiments.py  # CLI driver for the YAML
data/                 # dataset CSVs (git-ignored) + feature cache (data/cache/)
results/experiments.csv    # append-only experiment log (commit this)
```

## Running experiments

Experiments are defined in [`configs/experiments.yaml`](configs/experiments.yaml):
shared `defaults` are deep-merged into each named experiment (feature ladder
`E*`, framing ablations `A*`, rollouts `R*`, hyperparameters `H*`). Each run
trains on all transition rows (respecting `min_position`/`stride`), scores a
held-out sequence group (overall + final-transition Log Loss + per-class
costs), optionally runs a recursive rollout evaluation, and logs everything
to the `eventflow` wandb project plus one row in `results/experiments.csv`.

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
transition table ≈ 1.81, template LR ≈ 1.75 — compare against `log_loss_final`.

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
