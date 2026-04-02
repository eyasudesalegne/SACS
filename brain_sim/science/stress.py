"""Stress proxy + optional HPA state export utilities.

S3: Replace legacy "global mean firing stress" with a multi-signal proxy and
optionally drive a slow HPA axis.

This module is intentionally lightweight and *honest*:
- Outputs are unitless proxies.
- Defaults are heuristic and documented in ``stress_model.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np


def _sigmoid(x: float) -> float:
    """Numerically-stable logistic."""
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


@dataclass(frozen=True)
class StressProxyConfig:
    """Tier-A stress proxy configuration.

    Proxy definition:
        stress = sigmoid( slope * (w1*amy + w2*bnst - w3*pfc + w4*event + bias - midpoint) )

    Inputs should be normalized (recommended ~[0,1]) before calling.
    """

    w_amy: float = 1.0
    w_bnst: float = 1.0
    w_pfc: float = 1.0
    w_event: float = 1.0
    bias: float = 0.0
    midpoint: float = 0.5
    slope: float = 4.0
    clamp_min: float = 0.0
    clamp_max: float = 1.0

    def to_json(self) -> Dict[str, Any]:
        return {
            "w_amy": float(self.w_amy),
            "w_bnst": float(self.w_bnst),
            "w_pfc": float(self.w_pfc),
            "w_event": float(self.w_event),
            "bias": float(self.bias),
            "midpoint": float(self.midpoint),
            "slope": float(self.slope),
            "clamp": [float(self.clamp_min), float(self.clamp_max)],
        }


def compute_stress_proxy(
    *,
    amy: float,
    bnst: float,
    pfc: float,
    event: float = 0.0,
    cfg: Optional[StressProxyConfig] = None,
) -> float:
    """Compute Tier-A stress proxy in [0,1] (unitless)."""

    c = cfg or StressProxyConfig()
    lin = (
        c.w_amy * float(amy)
        + c.w_bnst * float(bnst)
        - c.w_pfc * float(pfc)
        + c.w_event * float(event)
        + c.bias
    )
    x = c.slope * (lin - c.midpoint)
    out = _sigmoid(x)
    return float(np.clip(out, c.clamp_min, c.clamp_max))


def event_value_at_time(t_s: float, events: Iterable[Mapping[str, Any]]) -> float:
    """Return summed event amplitude at time t.

    Each event item must be shaped like:
        {"t_start_s": float, "t_end_s": float, "amplitude": float}
    """
    t_s = float(t_s)
    val = 0.0
    for e in events:
        try:
            ts = float(e.get("t_start_s"))
            te = float(e.get("t_end_s"))
            a = float(e.get("amplitude", 0.0))
        except Exception:
            continue
        if ts <= t_s <= te:
            val += a
    return float(np.clip(val, 0.0, 1.0))


def validate_stress_series(x: np.ndarray, *, name: str = "stress") -> None:
    """Validate a stress-like proxy series under declared [0,1] bounds."""
    if x.size == 0:
        return
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains NaN/inf")
    if (x < -1e-6).any() or (x > 1.0 + 1e-6).any():
        raise ValueError(f"{name} out of declared [0,1] bounds")
