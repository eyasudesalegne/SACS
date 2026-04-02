from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .plot_utils import can_plot, save_lineplot
from .registry import register
from .types import AnalysisSpec, Json


def _infer_phases_from_trace(
    t: np.ndarray, trace: List[Dict[str, Any]]
) -> Optional[Dict[str, Tuple[float, float]]]:
    """Infer baseline/treatment/post phases from treatment trace rows.

    Trace rows may include fields like: time_phys_s/time_s/time, therapy_active, C.
    """

    if t.size < 2:
        return None
    dur_s = float(np.nanmax(t))
    if dur_s <= 0:
        return None
    if not trace:
        return None

    times = np.asarray(
        [
            float(row.get("time_phys_s", row.get("time_s", row.get("time", 0.0))))
            for row in trace
        ],
        dtype=float,
    )
    therapy_active = np.asarray([bool(row.get("therapy_active", False)) for row in trace], dtype=bool)
    conc = np.asarray([float(row.get("C", 0.0)) for row in trace], dtype=float)
    active = therapy_active | (conc > 1e-9)
    if not np.any(active):
        return None

    t_on = float(times[np.argmax(active)])
    t_off = float(times[np.where(active)[0][-1]])
    t_on = float(np.clip(t_on, 0.0, dur_s))
    t_off = float(np.clip(t_off, t_on, dur_s))

    # Ensure windows are non-empty.
    min_w = max(0.1 * dur_s, float(np.median(np.diff(t)) * 5))
    baseline_end = max(min_w, min(t_on, dur_s - 2 * min_w))
    baseline = (0.0, baseline_end)
    treatment_end = min(dur_s - min_w, max(t_off, baseline[1] + min_w))
    treatment = (baseline[1], treatment_end)
    post = (treatment[1], dur_s)
    return {"baseline": baseline, "treatment": treatment, "post": post}


def _auc_phase(t: np.ndarray, x: np.ndarray, phase: Tuple[float, float]) -> Optional[float]:
    lo, hi = phase
    m = (t >= lo) & (t <= hi)
    tt = t[m]
    xx = x[m]
    if tt.size < 2:
        return None
    return float(np.trapz(xx, tt))


def _half_time(
    t: np.ndarray,
    x: np.ndarray,
    phase: Tuple[float, float],
    baseline_mean: float,
    target_mean: float,
) -> Optional[float]:
    """Time to reach halfway between baseline and target after phase start."""
    lo, hi = phase
    if hi <= lo:
        return None
    m = (t >= lo) & (t <= hi)
    tt = t[m]
    xx = x[m]
    if tt.size < 3:
        return None
    halfway = baseline_mean + 0.5 * (target_mean - baseline_mean)
    if target_mean >= baseline_mean:
        idx = np.where(xx >= halfway)[0]
    else:
        idx = np.where(xx <= halfway)[0]
    if idx.size == 0:
        return None
    return float(tt[int(idx[0])] - lo)


@register(
    AnalysisSpec(
        name="treatment_phase",
        description="Phase-aligned treatment analytics (baseline/treatment/post). Proxy only; not clinical.",
        required_signals=("t",),
        default_params={
            "signals": [],
            "phases": None,
            "plot": True,
        },
    )
)
def treatment_phase(ctx: Json) -> Json:
    records = ctx.get("records") or {}
    params = ctx.get("params") or {}
    context = ctx.get("context") or {}
    t = np.asarray(records.get("t", []), dtype=float)

    if t.size < 3:
        return {
            "status": "skipped",
            "reason": "No/insufficient time axis 't'",
            "interpretation": "Requires time-series data; proxy only.",
        }

    # Determine phases (explicit preferred)
    phases_in = params.get("phases")
    phases: Optional[Dict[str, Tuple[float, float]]] = None
    if isinstance(phases_in, dict) and all(k in phases_in for k in ("baseline", "treatment", "post")):
        try:
            phases = {
                k: (float(phases_in[k][0]), float(phases_in[k][1]))
                for k in ("baseline", "treatment", "post")
            }
        except Exception:
            phases = None
    if phases is None:
        trace = context.get("treatment_trace")
        if isinstance(trace, list):
            phases = _infer_phases_from_trace(t, trace)

    if phases is None:
        return {
            "status": "skipped",
            "reason": "No treatment phases available (no trace or explicit phases)",
            "interpretation": "Provide phases explicitly or include treatment_trace to enable this analysis.",
        }

    signals: List[str] = list(params.get("signals") or [])
    if not signals:
        for k, v in records.items():
            if k == "t":
                continue
            try:
                arr = np.asarray(v, dtype=float)
                if arr.ndim == 1 and arr.size == t.size:
                    signals.append(k)
            except Exception:
                continue
        signals = signals[:6]

    report: Json = {
        "status": "ok",
        "phases": {k: [float(v[0]), float(v[1])] for k, v in phases.items()},
        "signals": {},
        "units": "unitless/proxy",
        "interpretation": "Phase-aligned proxy analytics; not clinically validated.",
    }

    for s in signals:
        try:
            x = np.asarray(records.get(s, []), dtype=float)
            if x.size != t.size:
                report["signals"][s] = {"status": "skipped", "reason": "signal length mismatch"}
                continue

            def _slice(phase: Tuple[float, float]) -> np.ndarray:
                lo, hi = phase
                m = (t >= lo) & (t <= hi)
                return x[m]

            base_x = _slice(phases["baseline"])
            treat_x = _slice(phases["treatment"])
            post_x = _slice(phases["post"])
            if base_x.size < 2 or treat_x.size < 2:
                report["signals"][s] = {"status": "skipped", "reason": "too few samples in phase"}
                continue

            base_mean = float(np.nanmean(base_x))
            treat_mean = float(np.nanmean(treat_x))
            post_mean = float(np.nanmean(post_x)) if post_x.size else float("nan")

            base_auc = _auc_phase(t, x, phases["baseline"])
            treat_auc = _auc_phase(t, x, phases["treatment"])
            post_auc = _auc_phase(t, x, phases["post"])
            half_t = _half_time(t, x, phases["treatment"], base_mean, treat_mean)

            report["signals"][s] = {
                "status": "ok",
                "baseline": {"mean": base_mean, "auc": base_auc},
                "treatment": {"mean": treat_mean, "auc": treat_auc},
                "post": {"mean": post_mean, "auc": post_auc},
                "delta_treatment_minus_baseline": {
                    "mean": float(treat_mean - base_mean),
                    "auc": None if (treat_auc is None or base_auc is None) else float(treat_auc - base_auc),
                },
                "rebound_post_minus_baseline": {
                    "mean": float(post_mean - base_mean) if np.isfinite(post_mean) else None,
                    "auc": None if (post_auc is None or base_auc is None) else float(post_auc - base_auc),
                },
                "half_response_time_s": half_t,
            }
        except Exception as e:
            report["signals"][s] = {"status": "error", "error": f"{type(e).__name__}: {e}"}

    if bool(params.get("plot", True)) and can_plot():
        for s in signals:
            if report["signals"].get(s, {}).get("status") == "ok":
                x = np.asarray(records.get(s, []), dtype=float)
                save_lineplot(
                    out_dir=context.get("plots_dir"),
                    fname="treatment_phase_signal.png",
                    x=t,
                    y=x,
                    title=f"Treatment phases: {s}",
                    xlabel="t (s)",
                    ylabel="proxy",
                    spans=[
                        (phases["baseline"], "baseline"),
                        (phases["treatment"], "treatment"),
                        (phases["post"], "post"),
                    ],
                    recipe_recorder=context.get("recipe_recorder"),
                    recipe={
                        "analysis": "treatment_phase",
                        "plot_kind": "line",
                        "title": f"Treatment phases: {s}",
                        "params": params,
                        "inputs": {"signal": s},
                    },
                )
                break

    return report
