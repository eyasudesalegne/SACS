from __future__ import annotations

"""Calibration targets registry (Phase 2).

Truthfulness policy
-------------------
Targets here are *explicit declarations* of what this schematic model is being
calibrated against. They are not claims about biological ground truth.

The targets file is designed to be:
- machine-readable
- stable across runs
- useful to reviewers (what was targeted, with units and rationale)
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        if v != v:  # NaN
            return None
        return v
    except Exception:
        return None


def build_calibration_targets_from_run(run_dir: Path) -> Dict[str, Any]:
    """Build a compact, explicit targets registry from an existing run folder.

    The registry includes several targets that may not be directly used by the
    surrogate fitting objective (e.g., severity/treatment direction). Those are
    recorded for transparency.
    """

    run_dir = Path(run_dir).resolve()

    # Pull a few baseline summaries from records (best effort).
    baseline: Dict[str, Any] = {}
    try:
        import numpy as np

        rec_path = run_dir / "records.npz"
        if rec_path.exists():
            with np.load(rec_path, allow_pickle=False) as z:
                for k in ("anxiety_index", "amy_rate_hz", "pfc_rate_hz"):
                    if k in z.files:
                        arr = np.asarray(z[k], dtype=float)
                        if arr.size and np.isfinite(arr).any():
                            baseline[k] = float(np.nanmean(arr))
    except Exception:
        baseline = {}

    targets: List[Dict[str, Any]] = []

    # Baseline rates (recorded, not necessarily used by surrogate fitting).
    if "amy_rate_hz" in baseline:
        targets.append(
            {
                "id": "baseline_amy_rate_hz",
                "kind": "baseline_rate",
                "metric": "amy_rate_hz",
                "unit": "Hz",
                "value": float(baseline["amy_rate_hz"]),
                "used_in_fit": False,
                "rationale": "Schematic baseline firing rate target (recorded from this run).",
            }
        )
    if "pfc_rate_hz" in baseline:
        targets.append(
            {
                "id": "baseline_pfc_rate_hz",
                "kind": "baseline_rate",
                "metric": "pfc_rate_hz",
                "unit": "Hz",
                "value": float(baseline["pfc_rate_hz"]),
                "used_in_fit": False,
                "rationale": "Schematic baseline firing rate target (recorded from this run).",
            }
        )

    # A surrogate calibration target derived from anxiety_index mean.
    anx = _safe_float(baseline.get("anxiety_index"))
    if anx is not None:
        targ = max(0.05, float(anx) * 0.9)  # heuristic: reduce by ~10%
    else:
        targ = 0.45
    targets.append(
        {
            "id": "target_mean_anxiety_proxy",
            "kind": "proxy_mean",
            "metric": "anxiety_proxy",
            "unit": "a.u.",
            "value": float(targ),
            "used_in_fit": True,
            "rationale": "Surrogate calibration objective derived from mean anxiety_index in this run.",
        }
    )

    # Coupling sign constraints (schematic; for reviewer transparency).
    targets.append(
        {
            "id": "coupling_sign_pfc_to_amyg",
            "kind": "coupling_sign",
            "pair": {"pre": "mPFC", "post": "CeA"},
            "expected": "inhibitory_or_control",
            "unit": "sign",
            "value": -1,
            "used_in_fit": False,
            "rationale": "Schematic constraint: prefrontal control is expected to suppress limbic output (sign-level).",
        }
    )

    # Severity direction (declared qualitative target; used in later validations).
    targets.append(
        {
            "id": "severity_increases_anxiety",
            "kind": "directional_effect",
            "variable": "severity",
            "metric": "anxiety_index",
            "unit": "direction",
            "value": +1,
            "used_in_fit": False,
            "rationale": "Declared behavior: severity↑ should shift anxiety_index upward (statistical, not per-run deterministic).",
        }
    )

    # One treatment direction.
    targets.append(
        {
            "id": "treatment_decreases_anxiety",
            "kind": "directional_effect",
            "variable": "treatment_intensity",
            "metric": "anxiety_index",
            "unit": "direction",
            "value": -1,
            "used_in_fit": False,
            "rationale": "Declared behavior: treatment intensity↑ should reduce anxiety_index (statistical).",
        }
    )

    return {
        "schema_version": 1,
        "created_utc": _utc_now(),
        "disclaimer": "Calibration targets are schematic; calibration ≠ biological inference.",
        "targets": targets,
    }


def save_calibration_targets(path: str | Path, payload: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return p
