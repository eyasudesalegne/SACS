from __future__ import annotations

"""Documented priors loader and resolver.

This implements the "magic number policy": all cross-cutting constants that
impact behavior should be defined in :mod:`brain_sim.params.priors.yaml` and
resolved at runtime, producing auditable run artifacts.
"""

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


def _load_yaml_resource() -> Dict[str, Any]:
    text = resources.files("brain_sim.params").joinpath("priors.yaml").read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        d = yaml.safe_load(text)
        return dict(d or {})
    except Exception:
        # Fall back to JSON-ish parsing if YAML isn't available.
        # This is intentionally strict to avoid silently accepting wrong formats.
        raise RuntimeError(
            "Failed to load priors.yaml. Install pyyaml (recommended) or ensure valid YAML."
        )


def _flatten(d: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, Mapping) and any(isinstance(v.get(x), (int, float)) for x in ("mean", "sigma", "min", "max")):
            out[key] = dict(v)
        elif isinstance(v, Mapping):
            out.update(_flatten(v, key))
    return out


def resolve_priors(
    *,
    rng: Optional[np.random.Generator] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve priors into concrete runtime values.

    Returns:
        (resolved_values, priors_used_payload)
    """

    raw = _load_yaml_resource()
    flat = _flatten(raw)
    rng = rng if rng is not None else np.random.default_rng(0)
    ov = dict(overrides or {})

    resolved: Dict[str, Any] = {}
    used: Dict[str, Any] = {"schema_version": "1.0", "priors": {}, "overrides": ov}

    for k, spec in flat.items():
        mean = spec.get("mean")
        sigma = spec.get("sigma", 0.0)
        lo = spec.get("min", None)
        hi = spec.get("max", None)
        rationale = spec.get("rationale", "")

        if k in ov:
            val = ov[k]
            sampled = False
        else:
            if isinstance(mean, (int, float)):
                if float(sigma) != 0.0:
                    val = float(rng.normal(float(mean), float(sigma)))
                    sampled = True
                else:
                    val = mean
                    sampled = False
            else:
                val = mean
                sampled = False

        # Clip if numeric.
        clipped = False
        if isinstance(val, (int, float)):
            v = float(val)
            if lo is not None:
                v2 = max(float(lo), v)
                clipped = clipped or (v2 != v)
                v = v2
            if hi is not None:
                v2 = min(float(hi), v)
                clipped = clipped or (v2 != v)
                v = v2
            # Preserve ints when priors were ints.
            if isinstance(mean, int) and float(sigma) == 0.0 and isinstance(v, float) and v.is_integer():
                val = int(v)
            else:
                val = v

        resolved[k] = val
        used["priors"][k] = {
            "mean": mean,
            "sigma": sigma,
            "min": lo,
            "max": hi,
            "rationale": rationale,
            "value": val,
            "sampled": sampled,
            "clipped": clipped,
        }

    return resolved, used
