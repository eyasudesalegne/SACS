"""Optional plotting utilities for analytics.

This module is intentionally optional: it imports matplotlib lazily.

Plot functions must not call ``plt.show()``; they return a figure (and possibly
axes) so the caller can decide how to display/save.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .analytics_core import AnalyticsResult, SimulationData




def infer_treatment_phases(data: SimulationData):
    """Infer baseline/treatment/post windows for shading overlays.

    Returns a dict {phase_name: (t0, t1)} or None if timing cannot be inferred.
    This is a thin, public wrapper around the internal helper used by
    treatment-aware analytics metrics.
    """

    try:
        from brain_sim.analytics_metrics import _infer_treatment_phases  # type: ignore
    except Exception:  # noqa: BLE001
        return None


# -----------------------------------------------------------------------------
# Compatibility helpers
#
# Some parts of the codebase (and older run replayers) expect these functions
# to exist. The GUI has its own plotting pipeline; for headless/CI we keep the
# outputs minimal and dependency-light.
# -----------------------------------------------------------------------------


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401

        return True
    except Exception:
        return False


def create_simple_plot_from_result(result: AnalyticsResult, out_dir=None) -> dict:
    if not _has_matplotlib():
        return {"plots": [], "note": "matplotlib not installed"}
    return {"plots": []}


def create_intermediate_plot_from_result(result: AnalyticsResult, out_dir=None) -> dict:
    if not _has_matplotlib():
        return {"plots": [], "note": "matplotlib not installed"}
    return {"plots": []}


def create_advanced_plot_from_result(result: AnalyticsResult, out_dir=None) -> dict:
    if not _has_matplotlib():
        return {"plots": [], "note": "matplotlib not installed"}
    return {"plots": []}
    return _infer_treatment_phases(data)


def _require_matplotlib():
    """Import matplotlib lazily.

    Matplotlib is an *optional* dependency (install with: brain-sim[analytics]).
    """

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Matplotlib is required for plotting. Install with: pip install brain-sim[analytics]"
        ) from e
    return plt


def raster_plot(
    data: SimulationData,
    *,
    max_spikes: int = 200_000,
    ax=None,
):
    """Raster plot from ``(t, gid)`` spikes.

    Parameters
    ----------
    max_spikes:
        Safety cap to avoid plotting millions of points.
    """

    plt = _require_matplotlib()
    sp = np.asarray(data.spikes)
    if sp.size == 0:
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        else:
            fig = ax.figure
        ax.text(0.1, 0.5, "No spikes.", transform=ax.transAxes)
        return fig

    if sp.shape[0] > max_spikes:
        sp = sp[np.linspace(0, sp.shape[0] - 1, max_spikes).astype(int)]

    t = sp[:, 0]
    gid = sp[:, 1]
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    else:
        fig = ax.figure
    ax.plot(t, gid, linestyle="", marker=",", markersize=1)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("global gid")
    ax.set_title("Spike raster")
    fig.tight_layout()
    return fig


def bar_region_metric(
    result: AnalyticsResult,
    metric_name: str,
    *,
    ax=None,
    title: Optional[str] = None,
):
    """Bar plot for a region-wise scalar metric."""

    plt = _require_matplotlib()
    m = result.region_metrics.get(metric_name)
    if m is None:
        raise KeyError(f"Metric not found: {metric_name}")
    names = sorted(m.values.keys())
    vals = [m.values[n] for n in names]

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(12, 4))
    else:
        fig = ax.figure

    ax.bar(names, vals)
    ax.set_ylabel(m.unit)
    ax.set_title(title or m.name)
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    return fig


def plot_time_series(
    result: AnalyticsResult,
    series_name: str,
    *,
    ax=None,
    title: Optional[str] = None,
    phase_overlays: Optional[Sequence[Tuple[str, float, float]]] = None,
):
    """Line plot for a time-series metric.

    Parameters
    ----------
    phase_overlays:
        Optional phase spans as ``[(label, t0, t1), ...]``. When provided, the
        spans are shaded for quick treatment/phase visualization.
    """

    plt = _require_matplotlib()
    ts = result.time_series.get(series_name)
    if ts is None:
        raise KeyError(f"Time series not found: {series_name}")

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    else:
        fig = ax.figure

    ax.plot(ts.t, ts.values)
    ax.set_xlabel("t (s)")
    ax.set_ylabel(ts.unit)
    ax.set_title(title or ts.name)

    if phase_overlays:
        for _, t0, t1 in phase_overlays:
            ax.axvspan(t0, t1, alpha=0.15)

    fig.tight_layout()
    return fig


def heatmap_matrix(
    result: AnalyticsResult,
    matrix_name: str,
    *,
    ax=None,
    title: Optional[str] = None,
):
    """Heatmap for a matrix metric (e.g., correlation matrix)."""

    plt = _require_matplotlib()
    mm = result.matrices.get(matrix_name)
    if mm is None:
        raise KeyError(f"Matrix metric not found: {matrix_name}")

    mat = np.asarray(mm.values, dtype=float)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    else:
        fig = ax.figure

    im = ax.imshow(mat, interpolation="nearest", aspect="auto")
    ax.set_xticks(range(len(mm.labels)))
    ax.set_yticks(range(len(mm.labels)))
    ax.set_xticklabels(mm.labels, rotation=90)
    ax.set_yticklabels(mm.labels)
    t = title or mm.name
    # Add mandatory disclaimers for functional connectivity matrices.
    if mm.unit == "corr" and (
        "correlation" in (mm.name or "").lower() or "functional_connectivity" in (mm.name or "").lower()
    ):
        t = f"{t}\nFunctional connectivity (correlation; undirected; not causal)"
    ax.set_title(t)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig
