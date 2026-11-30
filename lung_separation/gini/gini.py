"""Finite-sample spectral Gini calculations."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def spectral_gini(
    values: ArrayLike,
    *,
    normalize_to_unit: bool = True,
    epsilon: float = 1e-12,
    silence_threshold: float = 1e-10,
) -> tuple[float, float]:
    """Return raw and selected Gini values for a non-negative vector.

    The raw finite-sample form has maximum ``(F - 1) / F``.  The selected
    value is exactly normalized to ``[0, 1]`` unless ``normalize_to_unit`` is
    false.  Near-silent inputs deliberately return ``(nan, nan)``.
    """
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size < 2:
        raise ValueError("Gini calculation requires at least two values.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Gini input contains NaN or infinite values.")
    if np.min(x) < -epsilon:
        raise ValueError("Gini input must be non-negative.")

    x = np.maximum(x, 0.0)
    total = float(np.sum(x))
    if total <= silence_threshold:
        return float("nan"), float("nan")

    ordered = np.sort(x)
    count = ordered.size
    ranks = np.arange(1, count + 1, dtype=np.float64)
    weighted_sum = np.sum((count + 1 - ranks) * ordered)
    raw = ((count + 1) / count) - (2.0 / count) * (weighted_sum / total)
    raw = float(np.clip(raw, 0.0, (count - 1) / count))
    normalized = float(np.clip(raw * count / (count - 1), 0.0, 1.0))
    return raw, normalized if normalize_to_unit else raw
