"""Temperature scaling for predicted class probabilities.

Boosted trees trained on Log Loss are usually close to calibrated but can be
systematically over- or under-confident. Temperature scaling fixes that with a
single scalar ``T``: ``p_i ∝ p_i ** (1 / T)`` (equivalently, dividing the
logits by ``T``). ``T > 1`` softens, ``T < 1`` sharpens, ``T = 1`` is a no-op.
Argmax and ranking are unchanged, so only Log Loss moves.

``T`` must be fitted on rows the model was not trained on and that are not used
for reporting (the experiment runner uses the early-stopping eval set, drawn
from training sequences).
"""

import numpy as np
import pandas as pd

from eventflow.validation import EPS, multiclass_log_loss

_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


def apply_temperature(proba: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """Rescale probabilities by ``1 / temperature`` in log space, renormalised."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logp = np.log(np.clip(proba.to_numpy(dtype=float), EPS, 1.0)) / temperature
    logp -= logp.max(axis=1, keepdims=True)
    scaled = np.exp(logp)
    scaled /= scaled.sum(axis=1, keepdims=True)
    return pd.DataFrame(scaled, index=proba.index, columns=proba.columns)


def fit_temperature(
    proba: pd.DataFrame,
    y_true: pd.Series,
    classes: list[str],
    bounds: tuple[float, float] = (0.25, 4.0),
    tol: float = 1e-4,
) -> float:
    """Temperature minimising Log Loss of ``proba`` on ``y_true``.

    Golden-section search over ``log T`` (the loss is unimodal in ``T`` for
    temperature scaling), so no optimiser dependency is needed.
    """
    proba = proba.reindex(columns=classes)

    def loss(log_t: float) -> float:
        return multiclass_log_loss(
            y_true, apply_temperature(proba, np.exp(log_t)), classes
        )

    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    a = hi - _GOLDEN * (hi - lo)
    b = lo + _GOLDEN * (hi - lo)
    fa, fb = loss(a), loss(b)
    while hi - lo > tol:
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - _GOLDEN * (hi - lo)
            fa = loss(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + _GOLDEN * (hi - lo)
            fb = loss(b)
    return float(np.exp((lo + hi) / 2.0))
