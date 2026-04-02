from __future__ import annotations

"""Minimal AR(1) baseline model.

Reviewer intent: provide a simple, transparent baseline that can produce
time-series comparable to the main model outputs.

This baseline is intentionally lightweight:
- Fit AR(1) parameters per signal from an existing run's saved time-series.
- Simulate forward the same number of steps.

This is *not* a scientific claim; it is a complexity baseline.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AR1Params:
    phi: float
    c: float
    sigma: float


def fit_ar1(y: np.ndarray) -> Optional[AR1Params]:
    """Fit AR(1): y[t] = c + phi*y[t-1] + eps.

    Returns None if insufficient data.
    """
    y = np.asarray(y, dtype=float).ravel()
    if y.size < 8 or not np.isfinite(y).all():
        return None

    y0 = y[:-1]
    y1 = y[1:]

    # Least squares for [c, phi]
    X = np.column_stack([np.ones_like(y0), y0])
    try:
        beta, *_ = np.linalg.lstsq(X, y1, rcond=None)
        c = float(beta[0])
        phi = float(beta[1])
    except Exception:
        return None

    resid = y1 - (c + phi * y0)
    sigma = float(np.sqrt(np.maximum(np.mean(resid**2), 1e-12)))
    # Clamp to a stable range (baseline should not explode)
    phi = float(np.clip(phi, -0.99, 0.99))
    return AR1Params(phi=phi, c=c, sigma=sigma)


def simulate_ar1(params: AR1Params, *, y0: float, n: int, rng: np.random.Generator) -> np.ndarray:
    n = int(n)
    out = np.zeros(n, dtype=float)
    out[0] = float(y0)
    for i in range(1, n):
        eps = float(rng.normal(0.0, params.sigma))
        out[i] = params.c + params.phi * out[i - 1] + eps
    return out


def fit_and_simulate(y: np.ndarray, *, seed: int = 0) -> Tuple[Optional[AR1Params], Optional[np.ndarray]]:
    """Fit AR(1) to y and simulate a series of the same length."""
    p = fit_ar1(y)
    if p is None:
        return None, None
    rng = np.random.default_rng(int(seed))
    sim = simulate_ar1(p, y0=float(np.asarray(y, dtype=float).ravel()[0]), n=int(np.asarray(y).size), rng=rng)
    return p, sim
