"""Fit an affine sync model from manually matched anchor events.

An *anchor* is a pair of times ``(t_a, t_b)`` that the user has confirmed are the
same physical instant (a specific racket-shuttle contact, a serve, a clap...).
Given >=2 anchors spread across the clip we fit ``t_b = offset + rate * t_a`` by
least squares, which recovers both the start offset and any slow clock drift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AffineFit:
    offset: float
    rate: float
    residual_ms: float     # RMS anchor residual, milliseconds
    max_ms: float          # worst single-anchor residual, milliseconds
    n: int

    def summary(self) -> str:
        drift_pct = (self.rate - 1.0) * 100.0
        return (
            f"offset={self.offset:+.4f}s  rate={self.rate:.6f} "
            f"(drift {drift_pct:+.4f}%)  "
            f"rms={self.residual_ms:.1f}ms  max={self.max_ms:.1f}ms  n={self.n}"
        )


def fit_affine(anchors: list[tuple[float, float]], fit_rate: bool = True) -> AffineFit:
    """Fit t_b = offset + rate * t_a from anchor (t_a, t_b) pairs.

    With a single anchor (or fit_rate=False) rate is fixed to 1.0 and only the
    offset is estimated.
    """
    if not anchors:
        raise ValueError("need at least one anchor")
    A = np.array([a for a, _ in anchors], float)
    B = np.array([b for _, b in anchors], float)

    if len(anchors) == 1 or not fit_rate:
        rate = 1.0
        offset = float(np.mean(B - A))
    else:
        # least squares [t_a, 1] @ [rate, offset] = t_b
        M = np.column_stack([A, np.ones_like(A)])
        (rate, offset), *_ = np.linalg.lstsq(M, B, rcond=None)
        rate, offset = float(rate), float(offset)

    pred = offset + rate * A
    err = (B - pred) * 1000.0  # ms
    rms = float(np.sqrt(np.mean(err ** 2)))
    mx = float(np.max(np.abs(err))) if len(err) else 0.0
    return AffineFit(offset=offset, rate=rate, residual_ms=rms, max_ms=mx, n=len(anchors))
