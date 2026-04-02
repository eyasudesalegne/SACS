from __future__ import annotations

"""Bounded connectome weight fitting (Set 7).

Truthfulness policy
-------------------
This module performs *bounded* adjustment of model weights to match *chosen*
summary targets (e.g., baseline rates or simple protocol signatures).

It is a calibration utility for the schematic simulator. It is **not** a
biological inference procedure.

Design goals
------------
- No SciPy dependency (Windows/conda friendliness)
- Deterministic given seed
- Bounds respected by construction
- Produces a machine-readable report artifact
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from datetime import datetime, timezone

import numpy as np


@dataclass(frozen=True)
class FitBounds:
    """Multiplicative bounds for edge scaling."""

    min_scale: float = 0.5
    max_scale: float = 1.5


@dataclass(frozen=True)
class FitConfig:
    """Config for the lightweight bounded optimizer."""

    n_iter: int = 80
    step_sigma: float = 0.15
    elite_frac: float = 0.15
    seed: int = 0
    bounds: FitBounds = FitBounds()


ObjectiveFn = Callable[[Mapping[Tuple[str, str], float]], float]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(float(hi), max(float(lo), float(x))))


def fit_scales_bounded(
    edge_keys: Sequence[Tuple[str, str]],
    objective: ObjectiveFn,
    *,
    cfg: Optional[FitConfig] = None,
    init_scales: Optional[Mapping[Tuple[str, str], float]] = None,
) -> Tuple[Dict[Tuple[str, str], float], Dict[str, Any]]:
    """Fit multiplicative scales for edges within bounds.

    Parameters
    ----------
    edge_keys:
        The edges to tune.
    objective:
        Callable returning a scalar loss (lower is better).
    cfg:
        Fit configuration.
    init_scales:
        Optional initial scales per edge.

    Returns
    -------
    best_scales, report
    """

    cfg = cfg or FitConfig()
    rng = np.random.default_rng(int(cfg.seed))

    lo = float(cfg.bounds.min_scale)
    hi = float(cfg.bounds.max_scale)

    keys = list(edge_keys)
    if not keys:
        raise ValueError("edge_keys must be non-empty")

    x0 = {k: 1.0 for k in keys}
    if init_scales:
        for k, v in init_scales.items():
            if k in x0:
                x0[k] = _clip(float(v), lo, hi)

    def _eval(scales: Dict[Tuple[str, str], float]) -> float:
        v = float(objective(scales))
        if not np.isfinite(v):
            return float("inf")
        return v

    best = dict(x0)
    best_loss = _eval(best)

    history: List[Dict[str, Any]] = [{"iter": 0, "loss": best_loss}]

    n_elite = max(2, int(round(float(cfg.elite_frac) * float(cfg.n_iter))))
    for it in range(1, int(cfg.n_iter) + 1):
        # Sample perturbations in log-space for multiplicative stability
        cand = []
        for _ in range(max(8, n_elite * 6)):
            s = dict(best)
            for k in keys:
                # log-normal step
                step = float(rng.normal(0.0, float(cfg.step_sigma)))
                s[k] = _clip(float(s[k]) * float(np.exp(step)), lo, hi)
            cand.append(s)

        scored = [(c, _eval(c)) for c in cand]
        scored.sort(key=lambda t: t[1])

        elite = scored[:n_elite]
        # Update best
        if elite and elite[0][1] < best_loss:
            best, best_loss = dict(elite[0][0]), float(elite[0][1])

        history.append({"iter": it, "loss": float(best_loss)})

    report = {
        "schema_version": 1,
        "created_utc": _utc_now(),
        "disclaimer": "Fitting adjusts weights within bounds to match declared targets; Calibration ≠ biological inference.",
        "notes": [
            "Fitting adjusts weights within bounds to match targets; not a biological inference.",
            "This report reflects optimization of a user-chosen objective on a schematic model.",
        ],
        "config": {
            "n_iter": int(cfg.n_iter),
            "step_sigma": float(cfg.step_sigma),
            "elite_frac": float(cfg.elite_frac),
            "seed": int(cfg.seed),
            "bounds": {"min_scale": float(lo), "max_scale": float(hi)},
        },
        "objective": {"best_loss": float(best_loss)},
        "best_scales": {f"{k[0]}->{k[1]}": float(v) for k, v in best.items()},
        "history": history,
    }
    return best, report


# -------------------------
# Targets-driven convenience objective (Phase 2)
# -------------------------


def fit_scales_to_targets(
    edge_keys: Sequence[Tuple[str, str]],
    targets_payload: Mapping[str, Any],
    *,
    cfg: Optional[FitConfig] = None,
    init_scales: Optional[Mapping[Tuple[str, str], float]] = None,
) -> Tuple[Dict[Tuple[str, str], float], Dict[str, Any]]:
    """Fit edge scales to an explicit targets registry.

    Minimal viable implementation:
    - Uses the explicit target `target_mean_anxiety_proxy` (a unitless proxy).
    - Objective is a surrogate based on connectome drive vs control scaling.

    Other targets are carried into the report for transparency.
    """

    # Extract the target value (required, but we default if missing).
    tval = None
    for t in (targets_payload.get("targets", []) or []):
        if str(t.get("id", "")) == "target_mean_anxiety_proxy":
            tval = t.get("value", None)
            break
    try:
        target_mean = float(tval) if tval is not None else 0.45
    except Exception:
        target_mean = 0.45

    # Map edges into surrogate buckets.
    limbic = {"LA", "BLA", "CeA", "aBNST", "pBNST"}
    pfc = {"vmPFC", "mPFC", "dACC", "rACC", "DLPFC", "OFC"}

    def _base(region: str) -> str:
        return str(region).split("_")[0]

    def objective(scales: Mapping[Tuple[str, str], float]) -> float:
        drive = 0.0
        ctrl = 0.0
        for (pre, post), s in scales.items():
            pre_b = _base(pre)
            post_b = _base(post)
            if pre_b in limbic and post_b in limbic:
                drive += float(s)
            if pre_b in pfc and post_b in limbic:
                ctrl += float(s)
        # map surrogate to [0, 1]
        score = 1.0 / (1.0 + np.exp(-0.2 * (drive - ctrl)))
        return float((float(score) - float(target_mean)) ** 2)

    best, base_report = fit_scales_bounded(edge_keys, objective, cfg=cfg, init_scales=init_scales)

    # Objective breakdown + residuals.
    # (We compute score on the best scales.)
    def _score(scales: Mapping[Tuple[str, str], float]) -> float:
        drive = 0.0
        ctrl = 0.0
        for (pre, post), s in scales.items():
            pre_b = _base(pre)
            post_b = _base(post)
            if pre_b in limbic and post_b in limbic:
                drive += float(s)
            if pre_b in pfc and post_b in limbic:
                ctrl += float(s)
        return float(1.0 / (1.0 + np.exp(-0.2 * (drive - ctrl))))

    best_score = _score(best)
    residual = float(best_score - float(target_mean))

    report = dict(base_report)
    report["targets"] = targets_payload
    report["objective"] = {
        "name": "surrogate_drive_control_to_mean_anxiety_proxy",
        "best_loss": float(base_report.get("objective", {}).get("best_loss", float("nan"))),
        "components": [
            {
                "target_id": "target_mean_anxiety_proxy",
                "target": float(target_mean),
                "predicted": float(best_score),
                "residual": float(residual),
                "loss": float(residual * residual),
            }
        ],
    }
    report["constraints"] = {
        "bounds": report.get("config", {}).get("bounds", {}),
        "enforced": True,
    }
    report["failure_modes"] = [
        "If objective returns NaN/Inf, loss is treated as +Inf.",
        "Surrogate fit does not re-simulate dynamics; it calibrates a mapping proxy only.",
    ]

    return best, report


def save_weight_fit_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return p


# -------------------------
# Convenience: fit on a ConnectomeEdge list
# -------------------------

def apply_scales_to_edges(
    edges: Sequence[Any],
    scales: Mapping[Tuple[str, str], float],
) -> List[Any]:
    """Return new edges with w_mean scaled (w_std scaled proportionally).

    Works with :class:`brain_sim.connectome_schema.ConnectomeEdge`.
    """

    out = []
    for e in edges:
        k = (str(getattr(e, "pre_region")), str(getattr(e, "post_region")))
        s = float(scales.get(k, 1.0))
        w_mean = float(getattr(e, "w_mean")) * s
        w_std = float(getattr(e, "w_std")) * abs(s)
        out.append(
            type(e)(
                pre_region=e.pre_region,
                post_region=e.post_region,
                pre_cell_type=e.pre_cell_type,
                synapse_type=e.synapse_type,
                w_mean=w_mean,
                w_std=w_std,
                p_conn=e.p_conn,
                delay_ms_mean=e.delay_ms_mean,
                delay_ms_std=e.delay_ms_std,
                plasticity_scale=e.plasticity_scale,
            )
        )
    return out
