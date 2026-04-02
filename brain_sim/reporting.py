"""Run summaries for AI/LLM analysis.

Why this exists
---------------
Raw logs are noisy and incomplete (they depend on log cadence and stdout capture).
For consistent downstream analysis (including an external AI API), we generate a
structured *run_summary.json* plus a compact *run_summary_for_llm.txt*.

Design goals
------------
1) Deterministic: derived from simulator state + recorded metrics.
2) Token-efficient: the LLM text summary is concise and bounded.
3) Actionable: includes sanity checks, deltas, and treatment/PK context.

This is a mechanistic proxy, not a clinical device.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .diagnostics import PatientProfile, summarize_proxy_state, NONCLINICAL_DISCLAIMER
from .logger import logger


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def _mean_or(x: np.ndarray, default: float = 0.0) -> float:
    if x is None:
        return float(default)
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float(default)
    m = float(np.mean(x))
    return float(m) if np.isfinite(m) else float(default)


def _window_means(x: np.ndarray, frac: float = 0.2) -> Tuple[float, float]:
    """Return (start_mean, end_mean) over the first/last `frac` of samples."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0, 0.0
    k = max(1, int(np.ceil(frac * x.size)))
    return _mean_or(x[:k]), _mean_or(x[-k:])


def _collect_node_rates(sim) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, ref in getattr(sim, "nodes", {}).items():
        pop = getattr(ref, "pop", None)
        if pop is None:
            continue
        out[k] = _safe_float(getattr(pop, "rate_ema", 0.0))
    return out


def _collect_neuromod(sim) -> Dict[str, float]:
    nm = getattr(sim, "neuromodulators", None)
    if nm is None:
        return {}
    state = nm.get_state() or {}
    out: Dict[str, float] = {}
    for k, v in state.items():
        try:
            out[k] = _mean_or(np.asarray(v, dtype=float), default=0.0)
        except Exception:
            out[k] = 0.0
    return out


def _collect_weights(sim) -> Dict[str, Any]:
    blocks = getattr(sim, "synapse_blocks", []) or []
    if not blocks:
        return {
            "mean_weight": 0.0,
            "mean_abs_delta_weight": 0.0,
            "frac_at_bounds": 0.0,
            "blocks": [],
        }

    w_min = _safe_float(getattr(getattr(sim, "synapse_params", None), "w_min", 0.0), 0.0)
    w_max = _safe_float(getattr(getattr(sim, "synapse_params", None), "w_max", 5.0), 5.0)
    eps = 1e-6

    blk_summaries = []
    mean_w = []
    mean_abs_dw = []
    frac_bounds = []
    for b in blocks:
        m = getattr(b, "matrix", None)
        if m is None or getattr(m, "num_edges", 0) <= 0:
            continue
        w = np.asarray(m.w, dtype=float)
        w0 = np.asarray(getattr(m, "w0", w), dtype=float)
        dw = w - w0
        mw = _mean_or(w)
        mdw = _mean_or(np.abs(dw))
        fb = float(np.mean((w <= (w_min + eps)) | (w >= (w_max - eps))))
        mean_w.append(mw)
        mean_abs_dw.append(mdw)
        frac_bounds.append(fb)
        blk_summaries.append(
            {
                "src": getattr(getattr(b, "src", None), "key", "?"),
                "tgt": getattr(getattr(b, "tgt", None), "key", "?"),
                "is_inhibitory": bool(getattr(m, "is_inhibitory", False)),
                "num_edges": int(getattr(m, "num_edges", 0)),
                "mean_weight": float(mw),
                "mean_abs_delta_weight": float(mdw),
                "frac_at_bounds": float(fb),
                "gain": _safe_float(getattr(b, "gain", 1.0), 1.0),
            }
        )

    return {
        "mean_weight": float(_mean_or(np.asarray(mean_w), 0.0)),
        "mean_abs_delta_weight": float(_mean_or(np.asarray(mean_abs_dw), 0.0)),
        "frac_at_bounds": float(_mean_or(np.asarray(frac_bounds), 0.0)),
        "w_min": float(w_min),
        "w_max": float(w_max),
        "blocks": blk_summaries,
    }


def _collect_treatment(sim) -> Dict[str, Any]:
    tm = getattr(sim, "treatment_manager", None)
    tx = getattr(tm, "treatment", None) if tm is not None else None
    if tx is None:
        return {"active": False}
    pk = getattr(tx, "pk", None)
    return {
        "active": True,
        "name": str(getattr(tx, "name", "unknown")),
        "dose": _safe_float(getattr(tx, "dose", 0.0), 0.0),
        "conc": _safe_float(getattr(tx, "conc", 0.0), 0.0),
        "effect": _safe_float(getattr(tx, "effect", 0.0), 0.0),
        "pk": asdict(pk) if pk is not None else {},
    }


def _qc_checks(sim, summary: Dict[str, Any]) -> Dict[str, Any]:
    warnings = []
    errors = []

    # Rates sanity (very conservative). Units are Hz of EMA.
    rates = summary.get("rates_hz", {})
    if rates:
        max_rate = max(float(v) for v in rates.values())
        if not np.isfinite(max_rate):
            errors.append("Non-finite firing rate detected")
        elif max_rate > 200.0:
            warnings.append(f"Very high firing rate detected (max_rate_hz={max_rate:.1f})")

    # Weight bounds saturation
    w = summary.get("weights", {})
    frac_bounds = _safe_float(w.get("frac_at_bounds", 0.0), 0.0)
    if frac_bounds > 0.25:
        warnings.append(f"Large fraction of synapses at bounds (frac_at_bounds={frac_bounds:.2f})")

    # Spikes/metrics monotonicity
    metrics = getattr(sim, "metrics", {}) or {}
    steps = np.asarray(metrics.get("step", []), dtype=float)
    if steps.size and (np.diff(steps) < 0).any():
        warnings.append("Metrics step index is not monotonic")

    return {"errors": errors, "warnings": warnings}


def compute_run_summary(
    sim,
    patient_inputs: Optional[Dict[str, Any]] = None,
    severity: Optional[float] = None,
    profile: Optional[PatientProfile] = None,
) -> Dict[str, Any]:
    """Compute a structured summary suitable for an external AI API."""

    patient_inputs = dict(patient_inputs or {})
    profile = profile or PatientProfile(
        baseline_anxiety=float(patient_inputs.get("baseline_anxiety", 0.3)),
        cortisol_sensitivity=float(patient_inputs.get("cortisol_sensitivity", 1.0)),
        sleep_deficit=float(patient_inputs.get("sleep_deficit", 0.0)),
        prior_trauma=float(patient_inputs.get("prior_trauma", 0.0)),
        medication=patient_inputs.get("medication", None),
    )

    pred_end = summarize_proxy_state(sim)
    rates = _collect_node_rates(sim)
    neuromod = _collect_neuromod(sim)
    weights = _collect_weights(sim)
    treatment = _collect_treatment(sim)

    # Trajectory (if recorded)
    rec = getattr(sim, "records", {}) or {}
    traj = {}
    if "anxiety_index" in rec and rec["anxiety_index"]:
        x = np.asarray(rec["anxiety_index"], dtype=float)
        s0, s1 = _window_means(x, frac=0.2)
        traj["anxiety_index_start"] = float(s0)
        traj["anxiety_index_end"] = float(s1)
        traj["anxiety_index_min"] = float(np.nanmin(x)) if x.size else 0.0
        traj["anxiety_index_max"] = float(np.nanmax(x)) if x.size else 0.0
        traj["anxiety_index_delta"] = float(s1 - s0)

    if "questionnaire_proxy" in rec and rec["questionnaire_proxy"]:
        x = np.asarray(rec["questionnaire_proxy"], dtype=float)
        s0, s1 = _window_means(x, frac=0.2)
        traj["questionnaire_proxy_start"] = float(s0)
        traj["questionnaire_proxy_end"] = float(s1)
        traj["questionnaire_proxy_delta"] = float(s1 - s0)

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "disclaimer": NONCLINICAL_DISCLAIMER,
        "run": {
            "dt": _safe_float(getattr(sim, "dt", 0.0), 0.0),
            "duration": _safe_float(getattr(sim, "duration", 0.0), 0.0),
            "steps": int(getattr(sim, "steps", 0)),
            "seed": getattr(sim, "seed", None),
            "neuron_scale": _safe_float(getattr(sim, "neuron_scale", 0.0), 0.0),
            "plasticity_enabled": bool(getattr(sim, "plasticity_enabled", False)),
            "physiology_time_scale": _safe_float(getattr(sim, "physiology_time_scale", 1.0), 1.0),
            "baseline_bias_exc": _safe_float(getattr(sim, "baseline_bias_exc", 0.0), 0.0),
            "baseline_bias_inh": _safe_float(getattr(sim, "baseline_bias_inh", 0.0), 0.0),
        },
        "profile_inputs": patient_inputs,
        "profile": asdict(profile),
        "severity": _safe_float(severity, default=pred_end.get("anxiety_index", 0.0)),
        "treatment": treatment,
        "outcome_end": pred_end,
        "trajectory": traj,
        "neuromod_mean": neuromod,
        "rates_hz": rates,
        "weights": weights,
    }

    summary["qc"] = _qc_checks(sim, summary)

    # Deterministic non-clinical assessment fields.
    qp_end = _safe_float(pred_end.get("questionnaire_proxy", 0.0), 0.0)
    trend = "unknown"
    if "questionnaire_proxy_delta" in traj:
        d = _safe_float(traj.get("questionnaire_proxy_delta", 0.0), 0.0)
        if abs(d) < 0.5:
            trend = "stable"
        elif d < 0:
            trend = "decreasing"
        else:
            trend = "increasing"

    errs = summary["qc"].get("errors", []) or []
    warns = summary["qc"].get("warnings", []) or []
    confidence = "high" if not errs and len(warns) <= 1 else "medium" if not errs else "low"

    summary["assessment"] = {
        "questionnaire_proxy_end": float(qp_end),
        "trend": trend,
        "confidence": confidence,
    }
    return summary


def format_summary_for_llm(summary: Dict[str, Any], max_chars: int = 3500) -> str:
    """Token-efficient text summary for an LLM prompt."""
    run = summary.get("run", {})
    out = summary.get("outcome_end", {})
    traj = summary.get("trajectory", {})
    tx = summary.get("treatment", {})
    qc = summary.get("qc", {})

    lines = []
    lines.append("RUN METADATA")
    lines.append(
        f"dt={run.get('dt')}s duration={run.get('duration')}s steps={run.get('steps')} seed={run.get('seed')} "
        f"plasticity={run.get('plasticity_enabled')} physiology_time_scale={run.get('physiology_time_scale')}"
    )
    lines.append("")
    lines.append("FINAL READOUT")
    ai = _safe_float(out.get("anxiety_index", 0.0), 0.0)
    qp = _safe_float(out.get("questionnaire_proxy", 0.0), 0.0)
    amy = _safe_float(out.get("amy_rate_hz", 0.0), 0.0)
    pfc = _safe_float(out.get("pfc_rate_hz", 0.0), 0.0)
    bnst = _safe_float(out.get("bnst_rate_hz", 0.0), 0.0)
    cort = _safe_float(out.get("cort", 0.0), 0.0)
    ne = _safe_float(out.get("ne", 0.0), 0.0)
    ht = _safe_float(out.get("ht", 0.0), 0.0)
    lines.append(
        f"anxiety_index={ai:.3f} questionnaire_proxy={qp:.2f} amy_rate={amy:.2f}Hz pfc_rate={pfc:.2f}Hz bnst_rate={bnst:.2f}Hz"
    )
    lines.append(f"neuromod_end: Cort={cort:.3f} NE={ne:.3f} 5-HT={ht:.3f}")

    assess = summary.get("assessment", {})
    if assess:
        lines.append("")
        lines.append("ASSESSMENT")
        lines.append(f"trend={assess.get('trend')} confidence={assess.get('confidence')}")
    if traj:
        lines.append("")
        lines.append("TRAJECTORY (window means)")
        if "anxiety_index_start" in traj:
            a0 = _safe_float(traj.get("anxiety_index_start", 0.0), 0.0)
            a1 = _safe_float(traj.get("anxiety_index_end", 0.0), 0.0)
            ad = _safe_float(traj.get("anxiety_index_delta", 0.0), 0.0)
            amin = _safe_float(traj.get("anxiety_index_min", 0.0), 0.0)
            amax = _safe_float(traj.get("anxiety_index_max", 0.0), 0.0)
            lines.append(
                f"anxiety_index start={a0:.3f} end={a1:.3f} delta={ad:.3f} min={amin:.3f} max={amax:.3f}"
            )
        if "questionnaire_proxy_start" in traj:
            g0 = _safe_float(traj.get("questionnaire_proxy_start", 0.0), 0.0)
            g1 = _safe_float(traj.get("questionnaire_proxy_end", 0.0), 0.0)
            gd = _safe_float(traj.get("questionnaire_proxy_delta", 0.0), 0.0)
            lines.append(f"questionnaire_proxy start={g0:.2f} end={g1:.2f} delta={gd:.2f}")

    lines.append("")
    lines.append("TREATMENT")
    if tx.get("active"):
        pk = tx.get("pk", {})
        dose = _safe_float(tx.get("dose", 0.0), 0.0)
        conc = _safe_float(tx.get("conc", 0.0), 0.0)
        eff = _safe_float(tx.get("effect", 0.0), 0.0)
        lines.append(
            f"active={tx.get('name')} dose={dose:.3f} conc={conc:.3f} effect={eff:.3f} "
            f"half_life_hours={pk.get('half_life_hours')} onset_tau_days={pk.get('onset_tau_days')} emax={pk.get('emax')}"
        )
    else:
        lines.append("active=false")

    w = summary.get("weights", {})
    lines.append("")
    lines.append("SYNAPTIC WEIGHTS")
    mw = _safe_float(w.get("mean_weight", 0.0), 0.0)
    mdw = _safe_float(w.get("mean_abs_delta_weight", 0.0), 0.0)
    fb = _safe_float(w.get("frac_at_bounds", 0.0), 0.0)
    lines.append(
        f"mean_w={mw:.4f} mean_abs_delta_w={mdw:.4f} frac_at_bounds={fb:.3f} (bounds [{w.get('w_min')},{w.get('w_max')}])"
    )

    # QC
    errs = qc.get("errors", []) or []
    warns = qc.get("warnings", []) or []
    if errs or warns:
        lines.append("")
        lines.append("QC")
        for e in errs[:5]:
            lines.append(f"ERROR: {e}")
        for w in warns[:5]:
            lines.append(f"WARN: {w}")

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 200] + "\n...TRUNCATED...\n" + text[-200:]
    return text


def write_run_summary(out_dir: str | Path, summary: Dict[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "run_summary_for_llm.txt").write_text(format_summary_for_llm(summary), encoding="utf-8")
    logger.info(f"Wrote run summary to {out_dir}")
    return out_dir


def write_treatment_trace(out_dir: str | Path, trace_rows: list[dict[str, Any]] | None) -> Path:
    """Write treatment_trace.csv.

    This file is produced for every run (even if no treatment is active) to
    standardize downstream analysis.
    """

    import csv

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "treatment_trace.csv"

    rows = list(trace_rows or [])
    # Canonical columns (subset may be blank when treatment disabled)
    fieldnames = [
        "time_phys_s",
        "treatment",
        "dose_amount",
        "A_gut",
        "A_central",
        "C",
        "engagement",
        "therapy_active",
        "neuromod_gate_boost",
        "pathways",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            out = {k: r.get(k, "") for k in fieldnames}
            w.writerow(out)

    return path
