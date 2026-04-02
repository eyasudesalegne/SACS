from __future__ import annotations

"""Baseline comparison utilities (Phase 6).

Produces a minimal baseline model comparison artifact to justify model complexity.
"""

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..baselines.ar1 import fit_and_simulate


def _utc_now() -> str:
    return _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()


def _read_npz(path: Path) -> Optional[dict]:
    try:
        with np.load(str(path), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None


def _series_stats(y: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float).ravel()
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return {"mean": float("nan"), "end": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "end": float(finite[-1]),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def compare_baseline(run_dir: str | Path, *, seed: int = 0) -> Path:
    """Fit a simple AR(1) baseline to saved run time-series and compare.

    Writes `baseline_comparison.json` into run_dir.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    rec = _read_npz(run_dir / "records.npz") or {}
    out: Dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now(),
        "baseline": {
            "name": "ar1_fit",
            "disclaimer": "Baseline comparison only; not a scientific model.",
        },
        "signals": {},
        "summary": {},
        "inputs_used": ["records.npz"],
    }

    for key in ("anxiety_index", "amy_rate_hz", "pfc_rate_hz"):
        if key not in rec:
            continue
        y = np.asarray(rec[key], dtype=float)
        params, yb = fit_and_simulate(y, seed=seed)
        sig: Dict[str, Any] = {
            "main": _series_stats(y),
            "baseline": _series_stats(yb) if yb is not None else None,
            "fit_params": None,
        }
        if params is not None:
            sig["fit_params"] = {"phi": params.phi, "c": params.c, "sigma": params.sigma}
        if yb is not None:
            diff = np.asarray(y, dtype=float) - np.asarray(yb, dtype=float)
            finite = diff[np.isfinite(diff)]
            sig["rmse"] = float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan")
        out["signals"][key] = sig

    # A compact overall summary for UI.
    if "anxiety_index" in out["signals"] and out["signals"]["anxiety_index"].get("baseline"):
        main_mean = out["signals"]["anxiety_index"]["main"]["mean"]
        base_mean = out["signals"]["anxiety_index"]["baseline"]["mean"]
        out["summary"]["anxiety_mean_delta_main_minus_baseline"] = float(main_mean - base_mean)

    path = run_dir / "baseline_comparison.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    return path
