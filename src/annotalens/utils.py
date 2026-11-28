"""Small numeric helpers shared across modules."""

from __future__ import annotations

import math

import numpy as np


def safe_div(num: float, den: float) -> float:
    """``num / den``, or NaN when the ratio is undefined (den == 0).

    NaN is used deliberately to mean "not measurable" so it is never confused with
    a genuine zero; callers that combine values must use NaN-aware aggregation.
    """
    return float(num) / float(den) if den else float("nan")


def nan_to(value: float, default: float = 0.0) -> float:
    return default if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def finite_or_none(value):
    """Convert NaN/inf/numpy scalars to JSON-friendly Python values."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value
