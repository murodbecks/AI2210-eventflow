"""Shared configuration dataclasses for features, models, and experiments.

Every knob that :func:`eventflow.experiment.run_experiment` respects lives in
:class:`ExperimentConfig`, so an entire experiment is described by one (picklable,
wandb-loggable) object. Preprocessing ablations are just different
:class:`FeatureConfig` instances; hyperparameter experiments are different
``model`` dicts.
"""

from dataclasses import asdict, dataclass, field

from eventflow.utils import SEED

# All registered feature groups, in canonical order. Toggle subsets via
# FeatureConfig.feature_groups. Groups tagged ``requires_sensors`` depend on
# sensor columns and are the ones the reduced (event/time-only) rollout model
# must exclude, since generated events have no measurements.
ALL_FEATURE_GROUPS: tuple[str, ...] = (
    "last_events",
    "streaks",
    "window_shares",
    "time_since_last",
    "rows_since_last",
    "gaps",
    "expanding",
    "event_context",
    "system",
    "sensors",
)

# Feature sets used by the rollout ablation (spec section 4.4): a reduced
# event/time-only conditioning set vs. the full set used for prediction.
REDUCED_FEATURE_GROUPS: tuple[str, ...] = (
    "last_events",
    "streaks",
    "window_shares",
    "time_since_last",
    "rows_since_last",
    "gaps",
    "expanding",
    "event_context",
    "system",
)
FULL_FEATURE_GROUPS: tuple[str, ...] = ALL_FEATURE_GROUPS


@dataclass(frozen=True)
class FeatureConfig:
    """Declarative description of the causal feature pipeline.

    Parameters
    ----------
    feature_groups:
        Which feature groups to build (see ``ALL_FEATURE_GROUPS``).
    last_k:
        Number of most recent events (and subsystems) to expose as
        categorical lag features. ``last_event_1`` is the event at the
        current row, i.e. the most recent observation.
    window_sizes:
        Window lengths (in events) for rolling shares, gap statistics, and
        sensor statistics.
    event_classes:
        Fixed, ordered list of event classes used to build per-class columns
        (window shares, time-since-last). Pass the sorted unique classes of
        the full training data so train and rollout frames always produce
        identical columns. When ``None``, classes are derived from the data
        being transformed (fine for tests, not for train/serve consistency).
    use_cache / cache_dir:
        Cache built features to disk keyed by a hash of the config and data
        fingerprint, so hyperparameter sweeps reuse one feature build.
    """

    feature_groups: tuple[str, ...] = FULL_FEATURE_GROUPS
    last_k: int = 5
    window_sizes: tuple[int, ...] = (10, 20, 50)
    event_classes: tuple[str, ...] | None = None
    use_cache: bool = True
    cache_dir: str = "data/cache"

    def cache_key_fields(self) -> dict:
        """Fields that change feature values (cache-key relevant)."""
        return {
            "feature_groups": list(self.feature_groups),
            "last_k": self.last_k,
            "window_sizes": list(self.window_sizes),
            "event_classes": list(self.event_classes or []),
        }


@dataclass
class ExperimentConfig:
    """One full experiment: framing + features + model + evaluation + logging.

    Notes
    -----
    - ``min_position`` drops early warm-up transitions from *training* (test
      prefixes are all >= 90 events; EDA showed the first ~50 positions have a
      different event mix, e.g. RECOVERY is nearly absent).
    - ``stride`` subsamples transition rows for faster experiments.
    - ``sensor_dropout`` is the recursive-rollout robustness trick: with this
      probability per training sequence, the raw sensor columns of its last
      ``sensor_dropout_length`` events are masked to NaN *before* feature
      building, simulating the hollow tail of a recursive rollout.
    - ``rollout`` (optional dict) enables the recursive multi-step evaluation
      on validation prefixes. Keys: ``horizon``, ``n_samples``,
      ``temperature``, ``max_prefixes``, ``strategy`` ("sample" or "greedy").
    - ``save_model`` writes the fitted model to ``model_dir``.
    - ``group`` is the wandb run group. Leave it ``None``: it then defaults to
      ``<name>@fv<FEATURES_VERSION>``, so every seed of an experiment lands in
      one group no matter when or by whom it was run, while results from
      different feature code stay apart.
    - ``baseline`` names the experiment this one is compared against.
      ``scripts/summarize.py`` reports the paired per-seed difference
      (same seed = same validation split) against it.
    """

    name: str
    features: FeatureConfig = field(default_factory=FeatureConfig)
    min_position: int = 50
    stride: int = 1
    n_val_sequences: int = 500
    sequence_subsample: int | None = None
    eval_fraction: float = 0.05
    sensor_dropout: float = 0.0
    sensor_dropout_length: int = 10
    model_name: str = "catboost"
    model: dict = field(default_factory=dict)
    rollout: dict | None = None
    save_model: bool = False
    model_dir: str = "models"
    use_wandb: bool = True
    group: str | None = None
    baseline: str | None = None
    tags: tuple[str, ...] = ()
    seed: int = SEED

    def to_dict(self) -> dict:
        return asdict(self)
