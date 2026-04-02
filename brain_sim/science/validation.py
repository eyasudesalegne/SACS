"""Executable validation checks for a saved run directory.

S10 intent
---------
Turn "calibration targets" into executable, repeatable sanity checks that run
after every simulation and can be re-run from the GUI.

Truthfulness / scope
-------------------
These checks validate **artifacts and basic numerical sanity**. They do not
claim biological validity or causal inference.

The validator is designed to be:
- deterministic
- best-effort (can emit a report even if some artifacts are missing)
- strict about missing required artifacts (fails loudly)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from brain_sim.io.safe_np import safe_np_load

from .scientific_validation import validate_scientific, write_scientific_validation_report

SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _finite(x: float) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _load_npz(p: Path) -> Dict[str, np.ndarray]:
    """Load an NPZ file best-effort.

    Policy: refuse pickle/object arrays by default. Legacy escape hatch is controlled
    by BRAIN_SIM_ALLOW_LEGACY_UNSAFE_LOAD.
    """

    with safe_np_load(p) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def _split_quarters(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if x.size <= 0:
        return x, x
    n = int(x.size)
    q = max(1, n // 4)
    return x[:q], x[-q:]


@dataclass
class CheckResult:
    id: str
    status: str  # pass|fail|skip
    value: Any
    message: str
    threshold: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "value": self.value,
            "message": self.message,
        }
        if self.threshold is not None:
            d["threshold"] = self.threshold
        return d


DEFAULT_REQUIRED_ARTIFACTS = (
    "records.npz",
    "metrics.npz",
    "science_meta.json",
    "priors_used.json",
    "params_resolved.json",
    # Expected in new runs (S7–S9)
    "connectome_provenance.json",
    "plasticity_model.json",
    "functional_connectivity.json",
)


def validate_arrays(records: Dict[str, np.ndarray], metrics: Dict[str, np.ndarray]) -> List[CheckResult]:
    """Validation checks that only require in-memory arrays."""

    checks: List[CheckResult] = []

    # 1) NaN/Inf scan
    bad: List[str] = []
    for dname, dct in (("records", records), ("metrics", metrics)):
        for k, v in (dct or {}).items():
            try:
                a = np.asarray(v)
                if a.size == 0:
                    continue
                # Only check numeric arrays
                if np.issubdtype(a.dtype, np.number):
                    if not np.all(np.isfinite(a.astype(float, copy=False))):
                        bad.append(f"{dname}.{k}")
            except Exception:
                continue

    if bad:
        checks.append(CheckResult("nan_inf", "fail", {"non_finite": bad}, "Found NaN/Inf in numeric arrays"))
    else:
        checks.append(CheckResult("nan_inf", "pass", None, "All numeric arrays are finite"))

    # 2) Baseline firing rates (Hz) for key regions (if present)
    baseline_specs = [
        ("amy_rate_hz", 0.0, 200.0),
        ("pfc_rate_hz", 0.0, 200.0),
    ]
    for key, lo, hi in baseline_specs:
        if key not in records:
            checks.append(
                CheckResult(
                    f"baseline_{key}",
                    "skip",
                    None,
                    f"Missing {key} in records",
                    {"min": lo, "max": hi},
                )
            )
            continue
        arr = np.asarray(records[key], dtype=float)
        m = float(np.mean(arr)) if arr.size else float("nan")
        if _finite(m) and lo <= m <= hi:
            checks.append(CheckResult(f"baseline_{key}", "pass", m, f"Mean {key} within bounds", {"min": lo, "max": hi}))
        else:
            checks.append(CheckResult(f"baseline_{key}", "fail", m, f"Mean {key} out of bounds or non-finite", {"min": lo, "max": hi}))

    # 3) Drift checks (difference between last and first quartile)
    if "anxiety_index" in records:
        arr = np.asarray(records["anxiety_index"], dtype=float)
        first, last = _split_quarters(arr)
        d = float(np.mean(last) - np.mean(first)) if first.size and last.size else float("nan")
        thr = 0.5
        if _finite(d) and abs(d) <= thr:
            checks.append(CheckResult("drift_anxiety_index", "pass", d, "No large drift in anxiety_index", {"abs_max": thr}))
        else:
            checks.append(CheckResult("drift_anxiety_index", "fail", d, "Large drift in anxiety_index", {"abs_max": thr}))
    else:
        checks.append(CheckResult("drift_anxiety_index", "skip", None, "Missing anxiety_index in records", {"abs_max": 0.5}))

    # 4) Saturation checks
    if "anxiety_index" in records:
        arr = np.asarray(records["anxiety_index"], dtype=float)
        lo, hi = 0.02, 0.98
        frac = float(np.mean((arr <= lo) | (arr >= hi))) if arr.size else 0.0
        thr = 0.8
        if frac <= thr:
            checks.append(CheckResult("saturation_anxiety_index", "pass", frac, "anxiety_index not saturated", {"max_fraction": thr, "lo": lo, "hi": hi}))
        else:
            checks.append(CheckResult("saturation_anxiety_index", "fail", frac, "anxiety_index saturated near bounds", {"max_fraction": thr, "lo": lo, "hi": hi}))
    else:
        checks.append(CheckResult("saturation_anxiety_index", "skip", None, "Missing anxiety_index in records"))

    return checks


def validate_run_dir(
    run_dir: str | Path,
    *,
    required_artifacts: Iterable[str] = DEFAULT_REQUIRED_ARTIFACTS,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """Validate a run directory and return a machine-readable report dict."""

    run_dir = Path(run_dir).resolve()
    checks: List[CheckResult] = []

    # 0) Required artifacts
    req = list(required_artifacts)
    missing = [a for a in req if not (run_dir / a).exists()]
    if missing:
        checks.append(
            CheckResult(
                "artifacts_present",
                "fail",
                {"missing": missing},
                "Missing required artifacts; run is degraded",
                {"required": req},
            )
        )
    else:
        checks.append(CheckResult("artifacts_present", "pass", None, "All required artifacts present", {"required": req}))

    # Load arrays (best effort)
    records: Dict[str, np.ndarray] = {}
    metrics: Dict[str, np.ndarray] = {}

    rec_p = run_dir / "records.npz"
    met_p = run_dir / "metrics.npz"

    if rec_p.exists():
        try:
            records = _load_npz(rec_p)
        except Exception as e:  # noqa: BLE001
            checks.append(CheckResult("load_records", "fail", str(e), "Failed to load records.npz"))
    else:
        checks.append(CheckResult("load_records", "fail", None, "records.npz missing"))

    if met_p.exists():
        try:
            metrics = _load_npz(met_p)
        except Exception as e:  # noqa: BLE001
            checks.append(CheckResult("load_metrics", "fail", str(e), "Failed to load metrics.npz"))
    else:
        checks.append(CheckResult("load_metrics", "fail", None, "metrics.npz missing"))

    checks.extend(validate_arrays(records, metrics))

    # 5) Weight bounds check (uses plasticity_model.json if available)
    w_min, w_max = 0.0, 1.0
    pm_path = run_dir / "plasticity_model.json"
    pm = _load_json(pm_path) if pm_path.exists() else None
    if isinstance(pm, dict):
        try:
            b = pm.get("bounds", {}) or {}
            w_min = float(b.get("default_w_min", w_min))
            w_max = float(b.get("default_w_max", w_max))
        except Exception:
            pass

    mw = None
    for src in (records, metrics):
        if "mean_weight" in src:
            try:
                mw = float(np.mean(np.asarray(src["mean_weight"], dtype=float)))
            except Exception:
                mw = None
            break

    if mw is None:
        checks.append(CheckResult("weight_bounds", "skip", None, "mean_weight not found; cannot verify bounds", {"min": w_min, "max": w_max}))
    else:
        if _finite(mw) and (w_min - 1e-9) <= mw <= (w_max + 1e-9):
            checks.append(CheckResult("weight_bounds", "pass", mw, "Mean weight within declared bounds", {"min": w_min, "max": w_max}))
        else:
            checks.append(CheckResult("weight_bounds", "fail", mw, "Mean weight outside declared bounds", {"min": w_min, "max": w_max}))

    overall = "pass"
    if any(c.status == "fail" for c in checks):
        overall = "fail"
    elif all(c.status == "skip" for c in checks):
        overall = "skip"

    # Optional plots
    plots_dir = run_dir / "validation_plots"
    plots_written: List[str] = []
    if make_plots and records:
        try:
            plots_dir.mkdir(parents=True, exist_ok=True)
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            t = np.asarray(records.get("t", []), dtype=float)
            for key in ("amy_rate_hz", "pfc_rate_hz", "anxiety_index"):
                if key not in records:
                    continue
                y = np.asarray(records[key], dtype=float)
                if t.size != y.size or t.size == 0:
                    continue
                fig = plt.figure()
                ax = fig.add_subplot(111)
                ax.plot(t, y)
                ax.set_xlabel("t (s)")
                ax.set_ylabel(key)
                ax.set_title(f"{key} trace")
                out = plots_dir / f"{key}.png"
                fig.savefig(out, dpi=160, bbox_inches="tight")
                plt.close(fig)
                plots_written.append(out.name)
        except Exception:
            pass


    # Scientific sanity checks (Phase 4)
    scientific = {}
    try:
        scientific = validate_scientific(run_dir, records=records)
    except Exception as _e:  # noqa: BLE001
        scientific = {
            "schema_version": 1,
            "created_utc": _utc_now_iso(),
            "run_dir": str(run_dir),
            "overall_status": "skip",
            "checks": [],
            "notes": [f"Scientific validation failed to run: {_e}"],
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "run_dir": str(run_dir),
        "overall_status": overall,
        "scientific_overall_status": str(scientific.get("overall_status", "skip")),
        "scientific": scientific,
        "summary": {
            "num_checks": int(len(checks)),
            "num_fail": int(sum(1 for c in checks if c.status == "fail")),
            "num_skip": int(sum(1 for c in checks if c.status == "skip")),
            "plots": plots_written,
        },
        "checks": [c.to_dict() for c in checks],
        "thresholds": {
            "baseline": {
                "amy_rate_hz": {"min": 0.0, "max": 200.0},
                "pfc_rate_hz": {"min": 0.0, "max": 200.0},
            },
            "drift": {"anxiety_index_abs_max": 0.5},
            "saturation": {"anxiety_index_lo": 0.02, "anxiety_index_hi": 0.98, "max_fraction": 0.8},
            "required_artifacts": req,
        },
        "notes": [
            "Executable sanity checks for run artifacts and calibration targets.",
            "PASS means numeric sanity within configured thresholds; it is not biological validation.",
        ],
    }


def write_validation_report(run_dir: str | Path, *, make_plots: bool = True) -> Path:
    run_dir = Path(run_dir).resolve()
    report = validate_run_dir(run_dir, make_plots=make_plots)

    # Also persist scientific validation report (Phase 4) as a separate artifact.
    try:
        write_scientific_validation_report(run_dir, records=None)
    except Exception:
        # Best-effort: never crash validation on scientific report write.
        pass

    out = run_dir / "validation_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out