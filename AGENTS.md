# AGENTS.md

Instructions for AI agents working on this repository.

## Project

**EventFlow** — group project for AI2210 (Deep Learning & Neural Networks, MBZUAI). Task: given timestamped operational event histories from simulated systems, predict a probability distribution over the next event class. Evaluated with multiclass **Log Loss** (lower is better). Full spec: `assets/project_description.pdf`.

Hard rules from the spec — never violate these:

- `data/eventflow_test_labels.csv` is for **final evaluation only**. Never use it as training/validation data.
- Validation splits must respect time: no future information may leak into training.
- Report Log Loss consistently for all predictive results.

## Repository structure

```
eventflow/        # the Python package (installed editable; root layout, not src/)
notebooks/        # ALL Jupyter notebooks go here
tests/            # pytest tests; fast unit tests + data contract tests
data/             # dataset CSVs (git-ignored, download link in README)
assets/           # project description and other docs
pyproject.toml    # deps + build config (uv_build, module-root = "")
uv.lock           # locked dependencies — commit changes to it
```

## Environment & tooling

- Package manager: **uv only** (no pip/poetry/conda). Setup: `uv sync`. Run anything: `uv run <cmd>`.
- Add a dependency with `uv add <pkg>` (dev tools: `uv add --dev <pkg>`) — never edit `dependencies` by hand without syncing.
- Lint/format: `uv run ruff check .` and `uv run ruff format .`.
- Test: `uv run pytest`; fast unit tests only: `uv run pytest -m "not data"`; dataset contract tests: `uv run pytest -m data`.
- Keep tests fast: use small generated DataFrames for unit tests. Mark tests requiring downloaded CSVs with `@pytest.mark.data`; never read the final test labels in tests.
- Python >= 3.11.

## Working conventions

- **Notebooks**: put every notebook in `notebooks/`. Keep them runnable top-to-bottom; heavy logic belongs in the `eventflow` package, imported by the notebook.
- **Branching**: for experimental work (or anything involving substantial changes), switch to the team member's personal branch — `faiz`, `ibrahim`, or `abror` (pick the one matching who you're working with) — and commit/push there. Do **not** commit experimental work directly to `main` unless the user explicitly says so. Small fixes (typos, config, docs) may go straight to `main`.
- **Data**: CSVs in `data/` are git-ignored; never commit them or the test labels.
- Keep changes consistent with existing code style.

## Design decisions

The codebase should stay **clear, concise, and hackable** — one obvious place for each concern, no speculative infrastructure. The module roles below are **binding for all future work** (agents and humans); when in doubt, re-read them before adding code:

| Module | Role | Hard limits |
|---|---|---|
| `modeling.py` | Model classes only: `NextEventModel` interface (`fit`/`predict_proba` over raw histories), the torch training loop, registry (`make_model`). The neural models are `nn.Module`s themselves. | No metrics, no splits, no CLI, no data loading, no feature generation: inputs come from `processing.build_inputs`, scaling/encoding from `processing.DataProcessor` (`_encode` is the one model-side adapter: category codes for `nn.Embedding`). |
| `main.py` | The **only** entry point that trains: CLIs, data loading, split orchestration (`split_frames`), fitting, validation reporting, and one straight-line function per protocol — `train` (validation run), `generate` (the rollout analysis, `--rollout`), `predict_test` (the final protocol, `--test` / `--score-test`) and `tune`. | No metric implementations — import them from `evaluate` (diagnostics from `rollout`). |
| `evaluate.py` | Evaluation **library** only: splits, Log Loss (and future accuracy/F1-style helpers), prediction formats (`predict_next_proba`), final test scoring (`score_test`). | Never fits a model, never loads datasets, no CLI. |
| `rollout.py` | Generative-analysis **library**: the held-out prefix / real-continuation split (`split_prefixes`), autoregressive sampling (`rollout`: one last-row `predict_proba` per step, one sample at a time), the generation diagnostics and the examples table. Continuations are long frames (`sequence_id, sample, step, event_type`). | Never fits a predictor, never loads datasets, no CLI, no wandb — `main.generate` fits the generator and logs `gen/*`. Events only: it refuses models whose `inputs` read fields, sensors or timestamps a generated row cannot carry. |
| `processing.py` | All data processing: the per-event input frame (`build_inputs` — `raw` columns, `lags` of the event identity, `history` feature groups from `add_history_features`) and fitted, model-agnostic sklearn-style preprocessing (impute/scale/encode; `embedding_processor` preset). | No model knowledge — every model builds its inputs and fits its processor inside `fit`. |
| `utils.py` | Generic constants/helpers only (seed, data paths, wandb names, `.env` loading). | No model logic, no evaluation logic, no frame transformations. |

- **No premature infrastructure.** No experiment trackers, YAML config systems, feature caches, or runner frameworks until a concrete need appears. A ~200-line module beats a 10-file package nobody can hold in their head.
- **Rule of three for shared helpers.** Duplicating a 3-line trick next to its two users beats a premature shared module; extract only once 2+ models genuinely need the same thing.
- **Baselines are models too** — they implement the same interface, so any evaluation path works with them for free.
- **Val for decisions, test once at the end.** All model selection/tuning uses validation splits from the training data. The test labels are read only through `main.py --test --score-test`.
- **Experiment tracking** — see the *Experiment tracking* section below.

## Experiment tracking

wandb project and entity names are in `utils.py`. The API key lives in `.env` at the repo root — git-ignored, loaded by `utils.load_env()`, never printed or committed; the mirror rsync carries it to the HPC.

- **Where the code lives:** all wandb code is one `# --- tracking ---` section in `main.py`. `tracked(model, name, config)` is the one place a run is opened and finished: for its `with` block the model gets an optional `logger(payload, step)` sink for live per-batch metric streaming (neural models use it; Optuna pruning reports through it; the sink is detached and the run finished however the block ends). `log_run` then writes a finished run: curves replayed from `history_` for models that cannot stream (CatBoost), the `val/*` report and the features panel. Models never import wandb — they expose `history_` (per-step losses) and optionally `feature_importance()`. Numeric scaling / categorical encoding inside deep models reuses `processing.DataProcessor` (ordinal codes + standard scaling) rather than bespoke encoders. Tracking degrades to untracked runs when wandb is unavailable; `--no-track` skips it.
- **Metric vocabulary (fixed; nothing gets logged without a named home):**
  - `train/loss`, `train/holdout_loss` — per iteration/epoch: fitting loss and early-stopping holdout loss (their gap is the overfitting signal)
  - `val/log_loss` — **the** validation number: rows with test-length histories (≥ 90 events). Model selection happens here
  - `val/log_loss_last` — final transition of each validation sequence (the literal test question, few rows)
  - `val/accuracy`, `val/f1_macro` — top-1 accuracy and macro-averaged F1 on the main view rows (the rare-class counterweight; per-class detail lives in `features/class_cost_*`)
  - `features/importance`, `features/class_cost_<CLASS>` — the features panel
  - `gen/js_marginal`, `gen/js_bigram`, `gen/js_trigram`, `gen/distinct_bigram_*`, `gen/duplicate_rate_*`, `gen/examples` — the generative analysis (`--rollout N`): continuations sampled from every held-out prefix, scored against the real ones, in the generator's own validation run
  - `test/log_loss` — the real test protocol (`--test --score-test`), logged once at the end
- **Not logged to wandb:** baselines (run them as their own tracked runs: `--model marginal`, `--model previous_event`), the all-positions `log_loss_all`, and anything else without a named home. A new metric earns its prefix when a real need appears, never "just in case".
- **Run naming is manual and careful.** `--name` decides the wandb run name, and wandb is the only experiment log (no local result files) — nothing stops a duplicate name, so check the project before reusing one. Names are chosen by the human/agent launching the run — never generated by scripts, no auto-suffixes, no timestamps. Pattern: `{model}-{what-varies}-{NN}`, lowercase and short:
  - mention only what deviates from the defaults — defaults stay silent (all-columns is the CatBoost default and never appears in a name; the reduced mode does: `catboost-lag20-7cols`)
  - end with a manual two-digit attempt counter, bumped by hand when the same config is rerun: `catboost-lag40-allcols-00` → `-01` after a crash, `marginal-01`, `catboost-lag5-7cols-02`
- **Tuning (`--tune N`)** is the one exception to hand-made names: an Optuna study over `SEARCH_SPACES[model]` in `main.py`; every trial is a run `{study}-t{NN}` in the wandb group `{study}` (so the study name is hand-picked, e.g. `gru-tune-00`). One validation run per trial on the same split, minimised on `val/log_loss`; neural trials report their early-stopping loss each epoch and may be pruned (`PRUNE_AFTER`) — the validation split is never consulted for pruning.

## Report

- Keep the report **short, clear and concise** (the spec allows 5–8 pages excluding cover and references) and write nothing the team cannot defend.
- It is a deep learning course: modelling choices, training, experiments and the evidence behind each conclusion get the space; preprocessing and EDA get only what a design decision needs.
- Every number comes from a named run in the experiment log, never from memory. Prefer compact tables, and state which runs a figure is built from.
- After editing, compile the report to PDF so the change can be reviewed, and leave no build artifacts behind. Never commit or push the report without the user's approval.

## Compute

- Heavy training/evaluation runs on the **MBZUAI HPC cluster**, not locally (see the `mbzuai-hpc-guide` skill). Login nodes are scheduling-only — never run training there; inside `salloc`, always wrap work in `srun` (a bare `salloc ... bash script.sh` runs on the login node!).
- The cluster working copy lives at `~/AI2210-eventflow` (a `git` clone); mirror code changes there with `rsync` before each run, and reuse the `data/` CSVs already on the cluster.
- Agents never commit or push unless the user explicitly asks; show the diff first.
