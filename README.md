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
   uv run python -m eventflow.main --help   # the training / evaluation CLI
   uv run jupyter lab
   ```
   If you prefer activating the venv the classic way: `source .venv/bin/activate`.

### Day-to-day uv commands

- Add a dependency: `uv add <package>`
- Add a dev-only dependency: `uv add --dev <package>`
- Update everything to the latest allowed versions: `uv sync --upgrade`
- Lint/format: `uv run ruff check .` / `uv run ruff format .`

## Tests

```bash
uv run pytest              # all tests
uv run pytest -m "not data"  # fast unit tests; no dataset required
uv run pytest -m data       # dataset contract tests; requires data/ CSVs
```

The data tests use only the train and unlabeled test CSVs, never the final test labels.

## Modeling

All models implement `fit(histories)` / `predict_proba(histories)` over raw event
histories; `eventflow/evaluate.py` is the metrics library. Train from the CLI:

```bash
uv run python -m eventflow.main --model catboost                      # validation experiment, tracked to wandb
uv run python -m eventflow.main --model marginal                      # baseline: ~2.2 (the spec's uniform 1/14 is ln 14 ≈ 2.64)
uv run python -m eventflow.main --model catboost --test               # final: test predictions
uv run python -m eventflow.main --model catboost --test --score-test  # + final test Log Loss
```

**Inputs.** Every model is built on one per-event input frame
(`eventflow/processing.py`, `build_inputs`), chosen by its `inputs`:
`"raw"` (the event's own columns), `"lags"` (the last `n_lags` event
identities) and `"history"` or any subset of the history feature groups
(`window_shares`, `streaks`, `time_since`, `rows_since`, `gaps`, `expanding`,
`sensors`) — e.g. `--params '{"inputs": ["raw", "lags", "history"]}'`.
Each name is an ablation unit; the future-mutation tests in `tests/` guarantee
causality.

Tune a model with `--tune N` (Optuna over `SEARCH_SPACES` in `main.py`; each trial
is a wandb run in the group named by `--name`, e.g. `gru-tune-00`).

**Generative analysis.** `eventflow/rollout.py` turns a next-event model into a
generator: after the validation run, `--rollout N` samples continuations of `N`
events from every held-out prefix (several per prefix, `--samples`) and scores
them against the real continuations (`gen/*` in wandb): three Jensen-Shannon
divergences (event, bigram, trigram frequencies) and two diversity numbers. A
generated event carries only its type, so the generator's `inputs` must do
without per-event fields, sensors and timestamps:

```bash
uv run python -m eventflow.main --model transformer --rollout 30 --samples 10 \
    --params '{"inputs": ["lags", "window_shares", "streaks"]}' --name transformer-gen
```

Model selection happens on validation only; the test labels are final
evaluation, read only through `--score-test`. Runs are tracked to wandb
(skip with `--no-track`) under
the `--name` you pick — name runs by what varies (`catboost-lag10`,
`gru-feat`).

## Team Members
- Faiz Rizki Ramadhan
- Mohammed Ibrahim Awad
- Abror Shopulatov
