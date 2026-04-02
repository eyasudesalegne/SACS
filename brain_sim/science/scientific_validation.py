
"""Scientific sanity validation suite (Phase 4).

Purpose
-------
Encode a small set of **qualitative, testable** expectations for the model and
flag obvious pathological behavior. These checks are schematic and do not claim
biological validity.

Design
------
- Deterministic and best-effort.
- Prefer using existing sweep artifacts when available (cheap).
- Optionally runs a tiny "negative probe" with inhibition removed by flipping
  inhibitory edge signs (cheap, default ON but can be disabled).
- Writes a machine-readable report `scientific_validation_report.json`.

Policy / disclaimers
--------------------
- "Calibration ≠ biological inference."
- "Functional connectivity is correlation; not causal."
- "These checks validate internal consistency and declared directions only."
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from brain_sim.io.safe_np import safe_np_load

from ..simulation import SimulationWithAnalytics
from ..treatments import apply_severity_to_sim, apply_treatment
from ..connectome_data import load_connectome_edges_yaml, save_edges_yaml

SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _read_csv_rows(p: Path) -> List[Dict[str, Any]]:
    import csv
    out: List[Dict[str, Any]] = []
    try:
        with p.open("r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                out.append(dict(row))
    except Exception:
        return []
    return out


def _finite(x: float) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def _mean_safe(a: Sequence[float]) -> float:
    vals = [float(x) for x in a if _finite(x)]
    return float(np.mean(vals)) if vals else float("nan")


def _frac_sign(vals: Sequence[float], sign: int) -> float:
    vv = [float(x) for x in vals if _finite(float(x))]
    if not vv:
        return 0.0
    if sign > 0:
        return float(np.mean([v > 0 for v in vv]))
    if sign < 0:
        return float(np.mean([v < 0 for v in vv]))
    return float(np.mean([v == 0 for v in vv]))


def _badge(frac: float) -> str:
    if frac >= 0.8:
        return "pass"
    if frac >= 0.6:
        return "warn"
    return "fail"


def _pathology_flags(records: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Detect obvious pathological behavior in the current run."""
    out: Dict[str, Any] = {"flags": [], "values": {}}
    # Rate explosion
    for k, hi in (("amy_rate_hz", 250.0), ("pfc_rate_hz", 250.0)):
        if k in records:
            m = float(np.mean(np.asarray(records[k], dtype=float))) if records[k].size else float("nan")
            out["values"][f"mean_{k}"] = m
            if _finite(m) and m > hi:
                out["flags"].append(f"{k}_explodes")
    # Anxiety saturation
    if "anxiety_index" in records:
        a = np.asarray(records["anxiety_index"], dtype=float)
        frac = float(np.mean((a <= 0.02) | (a >= 0.98))) if a.size else 0.0
        out["values"]["anxiety_saturation_frac"] = frac
        if frac >= 0.9:
            out["flags"].append("anxiety_saturates")
    return out


def _declare_check(cid: str, status: str, value: Any, message: str, threshold: Any = None) -> Dict[str, Any]:
    d: Dict[str, Any] = {"id": cid, "status": status, "value": value, "message": message}
    if threshold is not None:
        d["threshold"] = threshold
    return d


def _severity_treatment_checks_from_sweep(run_dir: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Use Phase-3 seed sweep artifacts to evaluate directionality cheaply."""
    checks: List[Dict[str, Any]] = []
    used: List[str] = []
    table = run_dir / "seed_sweep_table.csv"
    if not table.exists():
        checks.append(_declare_check("severity_increases_anxiety", "skip", None, "seed_sweep_table.csv missing"))
        checks.append(_declare_check("treatment_decreases_anxiety", "skip", None, "seed_sweep_table.csv missing"))
        return checks, used

    rows = _read_csv_rows(table)
    if not rows:
        checks.append(_declare_check("severity_increases_anxiety", "skip", None, "seed sweep table unreadable/empty"))
        checks.append(_declare_check("treatment_decreases_anxiety", "skip", None, "seed sweep table unreadable/empty"))
        return checks, used

    used.append("seed_sweep_table.csv")
    sev = [float(r.get("severity_effect", "nan")) for r in rows]
    trt = [float(r.get("treatment_effect", "nan")) for r in rows]

    sev_frac = _frac_sign(sev, +1)
    trt_frac = _frac_sign(trt, -1)

    checks.append(
        _declare_check(
            "severity_increases_anxiety",
            _badge(sev_frac),
            {"frac_positive": sev_frac, "mean_effect": _mean_safe(sev), "n": len(rows)},
            "Severity↑ should increase anxiety_index (sign-consistency over seeds).",
            {"pass_if_frac>=0.8": True, "warn_if_frac>=0.6": True},
        )
    )
    checks.append(
        _declare_check(
            "treatment_decreases_anxiety",
            _badge(trt_frac),
            {"frac_negative": trt_frac, "mean_effect": _mean_safe(trt), "n": len(rows)},
            "Treatment↑ should decrease anxiety_index (sign-consistency over seeds).",
            {"pass_if_frac>=0.8": True, "warn_if_frac>=0.6": True},
        )
    )
    return checks, used


def _rate_range_check(records: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    specs = [
        ("amy_rate_hz", 0.0, 200.0),
        ("pfc_rate_hz", 0.0, 200.0),
    ]
    for k, lo, hi in specs:
        if k not in records:
            checks.append(_declare_check(f"rates_{k}_range", "skip", None, f"Missing {k}", {"min": lo, "max": hi}))
            continue
        m = float(np.mean(np.asarray(records[k], dtype=float))) if records[k].size else float("nan")
        if _finite(m) and lo <= m <= hi:
            checks.append(_declare_check(f"rates_{k}_range", "pass", m, f"Mean {k} within declared range", {"min": lo, "max": hi}))
        else:
            checks.append(_declare_check(f"rates_{k}_range", "fail", m, f"Mean {k} out of declared range", {"min": lo, "max": hi}))
    return checks


def _negative_probe_inhibition_removed(run_dir: Path, base_cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Run a tiny simulation with inhibitory edges flipped to excitatory.

    Returns a check dict and list of used files. This is intentionally short.
    """
    used: List[str] = []
    if os.environ.get("BRAIN_SIM_DISABLE_NEGATIVE_PROBES", "").strip() in ("1", "true", "yes"):
        return _declare_check("negative_probe_inhibition_removed", "skip", None, "Negative probes disabled via env var."), used

    # IMPORTANT (GUI): Scientific validation is useful in batch mode, but the GUI should not
    # silently run extra "probe" simulations after the user's run completes.
    # Those probes were the source of the observed unexpected second initialization blocks
    # (dt=0.5, duration~2s). Allow enabling explicitly via env var.
    if os.environ.get("BRAIN_SIM_GUI_PROCESS", "").strip() in ("1", "true", "yes") and os.environ.get(
        "BRAIN_SIM_ALLOW_VALIDATION_PROBES", ""
    ).strip() not in ("1", "true", "yes"):
        return (
            _declare_check(
                "negative_probe_inhibition_removed",
                "skip",
                None,
                "Skipped negative probe during GUI session (set BRAIN_SIM_ALLOW_VALIDATION_PROBES=1 to enable).",
            ),
            used,
        )

    # Load edges (uses override env if set; here we want default)
    try:
        obj = load_connectome_edges_yaml()
        used.append("connectome_edges.yaml")
        edges = list(obj.get("edges") or [])
    except Exception as e:  # noqa: BLE001
        return _declare_check("negative_probe_inhibition_removed", "skip", str(e), "Failed to load connectome edges for probe"), used

    # Flip inhibitory signs
    flipped = []
    inhib_count = 0
    for e in edges:
        ee = dict(e)
        if str(ee.get("sign", "+")).strip() == "-":
            inhib_count += 1
            ee["sign"] = "+"
        flipped.append(ee)

    if inhib_count == 0:
        # If there's no inhibition, that's already a red flag: cannot run probe meaningfully.
        return _declare_check(
            "negative_probe_inhibition_removed",
            "fail",
            {"inhibitory_edges": 0},
            "No inhibitory edges in connectome; inhibition appears absent.",
        ), used

    tmp_dir = run_dir / "validation_temp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / "connectome_edges_no_inhib.yaml"
    save_edges_yaml(tmp_path, flipped)
    used.append(str(tmp_path.relative_to(run_dir)))

    # Run very short sim using connectome override env var (read by connectome loader)
    old = os.environ.get("BRAIN_SIM_CONNECTOME_EDGES", "")
    os.environ["BRAIN_SIM_CONNECTOME_EDGES"] = str(tmp_path)

    try:
        duration = float(base_cfg.get("duration", 6.0))
        dt = float(base_cfg.get("dt", 0.5))
        # Keep probe cheap
        duration = min(6.0, max(2.0, duration * 0.1))
        seed = int(base_cfg.get("seed", 0))
        neuron_scale = float(base_cfg.get("neuron_scale", 1.0))

        sim = SimulationWithAnalytics(duration=duration, dt=dt, seed=seed, neuron_scale=neuron_scale)

        # Keep severity baseline; no treatment.
        try:
            apply_severity_to_sim(sim, float(base_cfg.get("severity", 0.0)), profile=str(base_cfg.get("profile", "default")))
        except Exception:
            pass

        sim.run(run_analytics=False)
        rec = sim.records or {}
        flags = _pathology_flags({k: np.asarray(v) for k, v in rec.items() if hasattr(v, "__len__")})
        # Expect pathology when inhibition is removed.
        if flags["flags"]:
            return _declare_check(
                "negative_probe_inhibition_removed",
                "pass",
                flags,
                "As expected, removing inhibition produces pathological behavior; validator would flag it.",
                {"expects_pathology": True},
            ), used
        return _declare_check(
            "negative_probe_inhibition_removed",
            "warn",
            flags,
            "Removing inhibition did not produce strong pathology in this short probe; consider longer probe or tighter thresholds.",
            {"expects_pathology": True},
        ), used
    except Exception as e:  # noqa: BLE001
        return _declare_check("negative_probe_inhibition_removed", "skip", str(e), "Negative probe failed to run"), used
    finally:
        if old:
            os.environ["BRAIN_SIM_CONNECTOME_EDGES"] = old
        else:
            os.environ.pop("BRAIN_SIM_CONNECTOME_EDGES", None)


def validate_scientific(
    run_dir: str | Path,
    *,
    records: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compute scientific sanity checks for a run directory."""
    run_dir = Path(run_dir).resolve()
    used_files: List[str] = []

    if records is None:
        # Load minimal arrays if needed (best-effort)
        rec_p = run_dir / "records.npz"
        if rec_p.exists():
            try:
                with safe_np_load(rec_p) as z:
                    records = {k: np.asarray(z[k]) for k in z.files}
                used_files.append("records.npz")
            except Exception:
                records = {}
        else:
            records = {}

    checks: List[Dict[str, Any]] = []

    # 1) Directionality checks using seed sweep, if present
    dir_checks, used = _severity_treatment_checks_from_sweep(run_dir)
    checks.extend(dir_checks)
    used_files.extend(used)

    # 2) Rates within schematic ranges
    checks.extend(_rate_range_check(records))

    # 3) Pathology in current run (should be absent)
    flags = _pathology_flags(records)
    if flags["flags"]:
        checks.append(_declare_check("pathology_current_run", "fail", flags, "Current run appears pathological (exploding rates / saturation)."))
    else:
        checks.append(_declare_check("pathology_current_run", "pass", flags, "No obvious pathological flags detected in current run."))

    # 4) Negative probe (inhibition removed)
    base_cfg = {}
    rs = _load_json(run_dir / "run_summary.json")
    if rs and isinstance(rs.get("run"), dict):
        base_cfg = dict(rs.get("run", {}))
    # defaults if missing
    base_cfg.setdefault("duration", 6.0)
    base_cfg.setdefault("dt", 0.5)
    base_cfg.setdefault("seed", 0)
    base_cfg.setdefault("neuron_scale", 1.0)
    base_cfg.setdefault("severity", 0.0)
    base_cfg.setdefault("profile", "default")
    probe_check, used = _negative_probe_inhibition_removed(run_dir, base_cfg)
    checks.append(probe_check)
    used_files.extend(used)

    overall = "pass"
    if any(c["status"] == "fail" for c in checks):
        overall = "fail"
    elif any(c["status"] == "warn" for c in checks):
        overall = "warn"
    elif all(c["status"] == "skip" for c in checks):
        overall = "skip"

    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": _utc_now_iso(),
        "run_dir": str(run_dir),
        "overall_status": overall,
        "checks": checks,
        "inputs_used": sorted(set(used_files)),
        "disclaimers": [
            "This is hypothesis exploration, not clinical inference.",
            "Functional connectivity is correlation; not causal.",
            "Calibration ≠ biological inference.",
        ],
        "notes": [
            "Scientific sanity checks encode declared qualitative directions and detect obvious pathology.",
            "PASS/WARN/FAIL refer to internal consistency with declared targets, not biological truth.",
        ],
    }
    return report


def write_scientific_validation_report(run_dir: str | Path, *, records: Optional[Dict[str, np.ndarray]] = None) -> Path:
    run_dir = Path(run_dir).resolve()
    report = validate_scientific(run_dir, records=records)
    out = run_dir / "scientific_validation_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out
