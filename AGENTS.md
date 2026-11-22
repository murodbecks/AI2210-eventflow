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
- **Experiments**: run them through Slurm (`scripts/slurm/submit_experiments.sh`), never on the login node. Compare results with `scripts/summarize.py` (run records in `results/runs/`), not ad-hoc CSVs.
- **Feature version**: bump `FEATURES_VERSION` in `eventflow/features.py` whenever a change alters existing feature values (bug fix, changed definition). Rerun affected experiments under their existing names; don't create renamed copies.
- Keep changes consistent with existing code style.
