from __future__ import annotations

"""Cheap first-pass sensitivity screening (Set 7).

Implements a "Sobol-lite" / one-at-a-time screening over edge scales:
- perturb each parameter up/down by a small delta
- measure objective change
- rank by absolute effect

Produces a tornado-style ranking suitable for UI display.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


ObjectiveFn = Callable[[Mapping[Tuple[str, str], float]], float]


@dataclass(frozen=True)
class SensitivityConfig:
    delta: float = 0.15
    seed: int = 0


def screen_edges_tornado(
    edge_keys: Sequence[Tuple[str, str]],
    objective: ObjectiveFn,
    *,
    base_scales: Optional[Mapping[Tuple[str, str], float]] = None,
    cfg: Optional[SensitivityConfig] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cfg = cfg or SensitivityConfig()
    rng = np.random.default_rng(int(cfg.seed))

    keys = list(edge_keys)
    base = {k: 1.0 for k in keys}
    if base_scales:
        for k, v in base_scales.items():
            if k in base:
                base[k] = float(v)

    base_loss = float(objective(base))

    rows: List[Dict[str, Any]] = []
    for k in keys:
        # symmetric multiplicative perturbation
        d = float(cfg.delta)
        up = dict(base)
        dn = dict(base)
        up[k] = float(base[k]) * (1.0 + d)
        dn[k] = float(base[k]) * max(1e-6, (1.0 - d))

        lu = float(objective(up))
        ld = float(objective(dn))
        rows.append(
            {
                "edge": f"{k[0]}->{k[1]}",
                "base_loss": float(base_loss),
                "loss_up": float(lu),
                "loss_down": float(ld),
                "delta": float(d),
                "effect": float(max(abs(lu - base_loss), abs(ld - base_loss))),
            }
        )

    rows.sort(key=lambda r: float(r.get("effect", 0.0)), reverse=True)

    report = {
        "schema_version": 1,
        "method": "one_at_a_time_tornado",
        "config": {"delta": float(cfg.delta), "seed": int(cfg.seed)},
        "base_loss": float(base_loss),
        "ranking": rows,
        "notes": [
            "Cheap screening only; not a full global sensitivity analysis.",
            "Effect is computed as max(|loss_up-base|, |loss_down-base|).",
        ],
    }
    return rows, report


def save_sensitivity_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return p
