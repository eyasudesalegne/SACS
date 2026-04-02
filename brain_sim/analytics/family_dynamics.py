from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .io import safe_json_save
from .plot_utils import ensure_plots_dir, set_matplotlib_headless
from .registry import register
from .types import AnalysisSpec, Json


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.nanmean(x)
    x = np.nan_to_num(x, nan=0.0)
    n = x.size
    if n < 2:
        return np.full(max_lag + 1, np.nan)
    c = np.correlate(x, x, mode="full")[n - 1 : n + max_lag]
    c0 = c[0] if c.size else 0.0
    if c0 == 0:
        return np.full(max_lag + 1, np.nan)
    return c / c0


def _integrated_autocorr_time(ac: np.ndarray) -> float:
    if ac.size < 2 or not np.isfinite(ac[1]):
        return float("nan")
    # sum positive lags until first non-positive
    s = 1.0
    for v in ac[1:]:
        if not np.isfinite(v) or v <= 0:
            break
        s += 2.0 * float(v)
    return float(s)


def _simple_changepoints(x: np.ndarray, k: int = 25, z: float = 3.0) -> List[int]:
    """Lightweight changepoint heuristic: rolling mean shifts beyond z*std."""
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmean(x) if np.isfinite(np.nanmean(x)) else 0.0)
    if x.size < 2 * k + 5:
        return []
    mu = np.convolve(x, np.ones(k) / k, mode="valid")
    d = np.diff(mu)
    sd = float(np.nanstd(d))
    if sd == 0 or not np.isfinite(sd):
        return []
    idx = np.where(np.abs(d) > z * sd)[0]
    # map back to original indices (center of window)
    cps = (idx + k).astype(int).tolist()
    # de-duplicate nearby
    out: List[int] = []
    last = -10**9
    for i in cps:
        if i - last >= k:
            out.append(i)
            last = i
    return out


@register(
    AnalysisSpec(
        name="dynamics",
        description="Autocorrelation/PSD/changepoints for a signal (proxy only).",
        required_signals=("t",),
        default_params={
            "signal": None,
            "max_lag": 200,
            "welch_nperseg": 256,
            "changepoint_window": 25,
            "changepoint_z": 3.0,
        },
    )
)
def dynamics(ctx: Json) -> Json:
    records = ctx.get("records") or {}
    params = ctx.get("params") or {}
    run_dir = Path(ctx.get("run_dir") or ".")

    t = np.asarray(records.get("t", []), dtype=float)
    if t.size < 3:
        return {
            "status": "skipped",
            "warnings": ["Time vector t is missing/too short."],
            "interpretation": "Exploratory proxy statistics; not clinically validated.",
        }

    sig = params.get("signal")
    if not sig:
        for k, v in records.items():
            if k == "t":
                continue
            try:
                arr = np.asarray(v, dtype=float)
                if arr.ndim == 1 and arr.size == t.size:
                    sig = k
                    break
            except Exception:
                continue
    if not sig:
        return {
            "status": "skipped",
            "warnings": ["No numeric 1D signal found matching t."],
            "interpretation": "Exploratory proxy statistics; not clinically validated.",
        }

    x = np.asarray(records.get(sig, []), dtype=float)
    if x.size != t.size or x.size < 3:
        return {
            "status": "skipped",
            "signal": sig,
            "warnings": ["Signal missing/shape mismatch."],
            "interpretation": "Exploratory proxy statistics; not clinically validated.",
        }

    dt = float(np.nanmedian(np.diff(t)))
    fs = 1.0 / dt if dt > 0 else float("nan")

    max_lag = int(params.get("max_lag", 200))
    ac = _autocorr(x, max_lag=max_lag)
    tau_int = _integrated_autocorr_time(ac)

    # PSD via Welch (SciPy optional)
    psd: Dict[str, Any] = {"status": "skipped", "reason": "scipy not available"}
    try:
        from scipy.signal import welch

        nperseg = int(params.get("welch_nperseg", 256))
        f, pxx = welch(np.nan_to_num(x, nan=0.0), fs=fs, nperseg=min(nperseg, x.size))
        dom_i = int(np.nanargmax(pxx)) if pxx.size else 0
        psd = {
            "status": "ok",
            "dominant_freq_hz": float(f[dom_i]) if f.size else float("nan"),
            "freq_hz": f.astype(float).tolist(),
            "power": pxx.astype(float).tolist(),
        }
        # simple band power (delta/theta/alpha/beta) if fs reasonable
        bands = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
        bp: Dict[str, float] = {}
        for name, (lo, hi) in bands.items():
            m = (f >= lo) & (f < hi)
            bp[name] = float(np.trapz(pxx[m], f[m])) if np.any(m) else 0.0
        psd["band_power"] = bp
    except Exception as e:
        psd = {"status": "skipped", "reason": f"{type(e).__name__}: {e}"}

    cps = _simple_changepoints(
        x,
        k=int(params.get("changepoint_window", 25)),
        z=float(params.get("changepoint_z", 3.0)),
    )

    report: Json = {
        "status": "ok",
        "signal": sig,
        "dt": dt,
        "fs_hz": fs,
        "autocorr": {
            "max_lag": max_lag,
            "values": ac.astype(float).tolist(),
            "integrated_time_steps": tau_int,
            "integrated_time_seconds": float(tau_int * dt) if np.isfinite(tau_int) else float("nan"),
        },
        "psd": psd,
        "changepoints": {"indices": cps, "times": [float(t[i]) for i in cps if 0 <= i < t.size]},
        "units": "unitless/proxy",
        "interpretation": "Exploratory dynamics descriptors; not clinically validated.",
        "warnings": [],
    }

    safe_json_save(run_dir / "dynamics_report.json", report)

    # Plots (optional)
    try:
        set_matplotlib_headless()
        import matplotlib.pyplot as plt

        plots_dir = ensure_plots_dir(run_dir)

        # autocorr
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_title(f"Autocorrelation (signal={sig})")
        ax.set_xlabel("lag (steps)")
        ax.set_ylabel("corr")
        ax.plot(np.arange(ac.size), ac)
        fig.tight_layout()
        out_path = plots_dir / "dynamics_autocorr.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        rec = context.get("recipe_recorder")
        if rec is not None:
            rec.record(
                analysis="dynamics",
                output_path=out_path,
                title=f"Autocorrelation (signal={sig})",
                plot_kind="autocorr",
                params=params,
                inputs={"signal": sig},
            )

        # psd
        if psd.get("status") == "ok":
            f = np.asarray(psd.get("freq_hz", []), dtype=float)
            pxx = np.asarray(psd.get("power", []), dtype=float)
            fig = plt.figure()
            ax = fig.add_subplot(111)
            ax.set_title(f"PSD (Welch) (signal={sig})")
            ax.set_xlabel("frequency (Hz)")
            ax.set_ylabel("power")
            ax.plot(f, pxx)
            fig.tight_layout()
            out_path = plots_dir / "dynamics_psd.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            rec = context.get("recipe_recorder")
            if rec is not None:
                rec.record(
                    analysis="dynamics",
                    output_path=out_path,
                    title=f"PSD (Welch) (signal={sig})",
                    plot_kind="psd",
                    params=params,
                    inputs={"signal": sig},
                )

        # changepoints
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_title(f"Signal with changepoints (signal={sig})")
        ax.set_xlabel("t")
        ax.set_ylabel("value")
        ax.plot(t, x)
        for i in cps:
            if 0 <= i < t.size:
                ax.axvline(t[i])
        fig.tight_layout()
        out_path = plots_dir / "dynamics_changepoints.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        rec = context.get("recipe_recorder")
        if rec is not None:
            rec.record(
                analysis="dynamics",
                output_path=out_path,
                title=f"Signal with changepoints (signal={sig})",
                plot_kind="changepoints",
                params=params,
                inputs={"signal": sig},
            )

        report["plots"] = [
            "plots/dynamics_autocorr.png",
            "plots/dynamics_psd.png" if psd.get("status") == "ok" else None,
            "plots/dynamics_changepoints.png",
        ]
        report["plots"] = [p for p in report["plots"] if p]
    except Exception as e:
        report["warnings"].append(f"Plotting skipped: {type(e).__name__}: {e}")

    report["artifacts"] = ["dynamics_report.json"]
    return report
