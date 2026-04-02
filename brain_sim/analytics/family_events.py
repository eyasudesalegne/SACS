from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .io import safe_json_save
from .plot_utils import can_plot, set_matplotlib_headless
from .registry import register
from .types import AnalysisSpec, Json


def _as_spike_times(spikes: Any) -> np.ndarray:
    """Extract spike times from various spike containers.

    Expected canonical format is Nx2 with (t, gid). We only use t.
    """
    if spikes is None:
        return np.asarray([], dtype=float)
    try:
        arr = np.asarray(spikes)
        if arr.ndim == 2 and arr.shape[1] >= 1:
            t = np.asarray(arr[:, 0], dtype=float)
            return t[np.isfinite(t)]
    except Exception:
        pass
    # List of tuples
    try:
        t = [float(s[0]) for s in spikes]
        return np.asarray(t, dtype=float)
    except Exception:
        return np.asarray([], dtype=float)


def _detect_bursts(t: np.ndarray, *, isi_thresh_s: float, min_spikes: int) -> List[Dict[str, Any]]:
    if t.size < min_spikes:
        return []
    t = np.sort(t)
    isi = np.diff(t)
    bursts: List[Dict[str, Any]] = []
    start = 0
    for i, dt in enumerate(isi, start=0):
        if dt > isi_thresh_s:
            end = i + 1
            if (end - start) >= min_spikes:
                seg = t[start:end]
                bursts.append(
                    {
                        "t_start": float(seg[0]),
                        "t_end": float(seg[-1]),
                        "n_spikes": int(seg.size),
                        "duration_s": float(seg[-1] - seg[0]),
                    }
                )
            start = end
    # last segment
    end = t.size
    if (end - start) >= min_spikes:
        seg = t[start:end]
        bursts.append(
            {
                "t_start": float(seg[0]),
                "t_end": float(seg[-1]),
                "n_spikes": int(seg.size),
                "duration_s": float(seg[-1] - seg[0]),
            }
        )
    return bursts


def _detect_synchrony(t: np.ndarray, *, bin_s: float, threshold: float) -> Dict[str, Any]:
    if t.size < 2 or bin_s <= 0:
        return {"status": "skipped", "reason": "Insufficient spikes"}
    lo = float(np.min(t))
    hi = float(np.max(t))
    nb = max(1, int(np.ceil((hi - lo) / bin_s)))
    edges = lo + bin_s * np.arange(nb + 1)
    counts, _ = np.histogram(t, bins=edges)
    thr = int(np.ceil(np.quantile(counts, threshold))) if 0 < threshold < 1 else int(threshold)
    idx = np.where(counts >= thr)[0]
    events = [{"t": float(edges[i]), "count": int(counts[i])} for i in idx]
    return {
        "status": "ok",
        "bin_s": float(bin_s),
        "threshold": float(threshold),
        "count_threshold": int(thr),
        "n_events": int(len(events)),
        "events": events[:200],
    }


@register(
    AnalysisSpec(
        name="event_analysis",
        description="Event/burst/synchrony analysis from spikes (schematic).",
        required_signals=("t",),
        default_params={
            "isi_thresh_s": 0.01,
            "min_spikes": 5,
            "sync_bin_s": 0.05,
            "sync_threshold": 0.95,
            "plot": False,
        },
    )
)
def event_analysis(ctx: Json) -> Json:
    spikes = ctx.get("spikes")
    params = ctx.get("params") or {}
    run_dir = Path((ctx.get("context") or {}).get("run_dir", ctx.get("run_dir", ".")))
    plots_dir = Path((ctx.get("context") or {}).get("plots_dir", run_dir / "plots"))
    plots_dir.mkdir(parents=True, exist_ok=True)

    t = _as_spike_times(spikes)
    if t.size == 0:
        rep: Json = {"status": "skipped", "reason": "No spikes provided"}
        safe_json_save(run_dir / "event_analysis.json", rep)
        return rep

    bursts = _detect_bursts(t, isi_thresh_s=float(params.get("isi_thresh_s", 0.01)), min_spikes=int(params.get("min_spikes", 5)))
    sync = _detect_synchrony(t, bin_s=float(params.get("sync_bin_s", 0.05)), threshold=float(params.get("sync_threshold", 0.95)))

    rep = {
        "status": "ok",
        "n_spikes": int(t.size),
        "t_min": float(np.min(t)),
        "t_max": float(np.max(t)),
        "bursts": {
            "isi_thresh_s": float(params.get("isi_thresh_s", 0.01)),
            "min_spikes": int(params.get("min_spikes", 5)),
            "n_bursts": int(len(bursts)),
            "items": bursts[:200],
        },
        "synchrony": sync,
        "disclaimer": "Event analyses are exploratory and schematic; not clinically validated.",
    }

    safe_json_save(run_dir / "event_analysis.json", rep)

    if bool(params.get("plot", False)) and can_plot():
        set_matplotlib_headless()
        try:
            import matplotlib.pyplot as plt

            fig = plt.figure()
            ax = fig.add_subplot(111)
            # Raster-like 1D spikes (global)
            ax.vlines(t, 0, 1)
            ax.set_title("Spike events (global)")
            ax.set_xlabel("time (s)")
            ax.set_yticks([])
            out = plots_dir / "events_spikes.png"
            fig.tight_layout()
            fig.savefig(out, dpi=160)
            plt.close(fig)
            rec = context.get("recipe_recorder")
            if rec is not None:
                rec.record(
                    analysis="event_analysis",
                    output_path=out,
                    title="Spike events (global)",
                    plot_kind="raster_1d",
                    params=params,
                    inputs={"n_spikes": int(t.size)},
                )
        except Exception:
            pass

    return rep

