from __future__ import annotations

"""Stability / robustness badges (Phase 3).

Lightweight, deterministic heuristics that summarize whether a claimed effect
survives seed noise.

These badges are *not* statistical proof; they are intended as an at-a-glance
robustness signal.
"""

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class BadgePolicy:
    """Thresholds for PASS/WARN/FAIL based on sign consistency."""

    pass_frac: float = 0.8
    warn_frac: float = 0.6


def sign_consistency_badge(
    effects: Sequence[float], expected_sign: int, *, policy: BadgePolicy | None = None
) -> Mapping[str, object]:
    """Compute PASS/WARN/FAIL based on fraction of seeds matching sign."""

    policy = policy or BadgePolicy()
    vals = [float(x) for x in effects if x == x]  # drop NaN
    if not vals:
        return {"status": "SKIP", "frac": 0.0, "n": 0, "message": "No valid effect samples."}

    sgn = 1 if expected_sign >= 0 else -1
    good = sum(1 for v in vals if (v * sgn) > 0)
    frac = good / max(1, len(vals))

    if frac >= float(policy.pass_frac):
        status = "PASS"
    elif frac >= float(policy.warn_frac):
        status = "WARN"
    else:
        status = "FAIL"

    return {
        "status": status,
        "frac": float(frac),
        "n": int(len(vals)),
        "expected_sign": int(sgn),
        "message": f"{good}/{len(vals)} seeds match expected sign.",
    }


def summarize_distribution(values: Iterable[float]) -> Mapping[str, float]:
    vals = [float(v) for v in values if v == v]
    if not vals:
        return {"n": 0.0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(1, n - 1)
    std = var ** 0.5
    return {"n": float(n), "mean": float(mean), "std": float(std), "min": float(min(vals)), "max": float(max(vals))}
