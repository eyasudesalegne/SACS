"""Backwards-compatible analytics API.

Historically, :mod:`brain_sim.analytics` exposed a set of free functions that
operated directly on a live :class:`~brain_sim.simulation.SimulationWithAnalytics`
object and returned plain dictionaries.

This module keeps those public entry points working for the current CLI/GUI and
tests, while delegating the actual work to a new, typed analytics framework:

* :mod:`brain_sim.analytics_core` – data model + SimulationData snapshots
* :mod:`brain_sim.analytics_registry` – metric registry / plugin system
* :mod:`brain_sim.analytics_metrics` – registered metric implementations
* :mod:`brain_sim.analytics_runner` – orchestration (run_analytics)
* :mod:`brain_sim.analytics_plotting` – optional plotting helpers

The compatibility layer returns *plain dicts* so callers may keep adding
ad-hoc keys (e.g. the GUI adds a "predicted_anxiety" field).
For research code that wants the typed result object, use
:func:`run_all_analytics_result`.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .analytics_config import AnalyticsConfig
from .analytics_core import AnalyticsResult, SimulationData
from .analytics_io import save_analytics
from .analytics_plotting import (
    create_advanced_plot_from_result,
    create_intermediate_plot_from_result,
    create_simple_plot_from_result,
)
from .analytics_registry import list_metrics
from .analytics_runner import run_analytics

# Import metric registrations on module import so the registry is populated.
# This import is intentionally side-effectful.
from . import analytics_metrics as _analytics_metrics  # noqa: F401


# -------------------------
# Legacy helpers (kept for compatibility)
# -------------------------


def _region_spike_times(sim, region):
    """Legacy helper used by older code paths."""

    lo = int(region.global_offset)
    hi = int(region.global_offset) + int(region.neuron_count)
    return [t for (t, gid) in sim.spikes if lo <= gid < hi]


def simple_firing_rates(sim) -> Dict[str, float]:
    """Legacy: mean firing rate per region (Hz per neuron)."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(data, metrics=["simple_firing_rates"])
    rm = res.region_metrics["simple_firing_rates"]
    return dict(rm.values)


def simple_spike_counts(sim) -> Dict[str, int]:
    """Legacy: total spike count per region."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(data, metrics=["simple_spike_counts"])
    rm = res.region_metrics["simple_spike_counts"]
    return {k: int(v) if np.isfinite(v) else 0 for k, v in rm.values.items()}


def intermediate_isi_cv(sim) -> Dict[str, float]:
    """Legacy: ISI CV per region."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(data, metrics=["intermediate_isi_cv"])
    return dict(res.region_metrics["intermediate_isi_cv"].values)


def intermediate_fano_factor(sim, bin_s: float = 0.05) -> Dict[str, float]:
    """Legacy: Fano factor per region."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(
        data,
        metrics=["intermediate_fano_factor"],
        overrides={"intermediate_fano_factor": {"bin_s": float(bin_s)}},
    )
    return dict(res.region_metrics["intermediate_fano_factor"].values)


def advanced_burst_detection(sim, isi_thresh_s: float = 0.02, min_spikes: int = 3) -> Dict[str, int]:
    """Legacy: burst proxy per region."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(
        data,
        metrics=["advanced_burst_detection"],
        overrides={
            "advanced_burst_detection": {"isi_thresh_s": float(isi_thresh_s), "min_spikes": int(min_spikes)}
        },
    )
    rm = res.region_metrics["advanced_burst_detection"]
    return {k: int(v) if np.isfinite(v) else 0 for k, v in rm.values.items()}


def advanced_synaptic_plasticity_trends(sim) -> Dict[str, Any]:
    """Legacy: synaptic plasticity time-series recorded by the simulation."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(data, metrics=["advanced_synaptic_plasticity_trends"])
    return dict(res.misc.get("advanced_synaptic_plasticity_trends", {}))


def advanced_neuromodulator_correlation(sim) -> Dict[str, float]:
    """Legacy: correlation between synaptic weight and neuromodulator traces."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(data, metrics=["advanced_neuromodulator_correlation"])
    if "advanced_neuromodulator_correlation" not in res.region_metrics:
        return {}
    return dict(res.region_metrics["advanced_neuromodulator_correlation"].values)


def advanced_spike_entropy(sim, bin_s: float = 0.05) -> Dict[str, float]:
    """Legacy: entropy of binned pooled spike counts per region."""

    data = SimulationData.from_sim(sim)
    res = run_analytics(
        data,
        metrics=["advanced_spike_entropy"],
        overrides={"advanced_spike_entropy": {"bin_s": float(bin_s)}},
    )
    return dict(res.region_metrics["advanced_spike_entropy"].values)


# -------------------------
# Plotting (legacy API)
# -------------------------


def create_simple_plot(sim, ax=None):
    """Legacy simple plot.

    Uses existing metrics if already computed; otherwise runs the minimal set.
    """

    ar = getattr(sim, "analytics_result_obj", None)
    if isinstance(ar, AnalyticsResult) and "simple_firing_rates" in ar.region_metrics:
        res = ar
    else:
        data = SimulationData.from_sim(sim)
        res = run_analytics(data, metrics=["simple_firing_rates", "simple_spike_counts"])
    return create_simple_plot_from_result(res, ax=ax)


def create_intermediate_plot(sim, ax=None):
    ar = getattr(sim, "analytics_result_obj", None)
    if isinstance(ar, AnalyticsResult) and "intermediate_isi_cv" in ar.region_metrics:
        res = ar
    else:
        data = SimulationData.from_sim(sim)
        res = run_analytics(data, metrics=["intermediate_isi_cv", "intermediate_fano_factor"])
    return create_intermediate_plot_from_result(res, ax=ax)


def create_advanced_plot(sim, ax=None):
    ar = getattr(sim, "analytics_result_obj", None)
    if isinstance(ar, AnalyticsResult) and "advanced_synaptic_plasticity_trends" in ar.misc:
        res = ar
    else:
        data = SimulationData.from_sim(sim)
        res = run_analytics(data, metrics=["advanced_synaptic_plasticity_trends"])
    return create_advanced_plot_from_result(res, ax=ax)


# -------------------------
# New API (typed)
# -------------------------


def run_all_analytics_result(sim_or_data, config: Optional[AnalyticsConfig] = None) -> AnalyticsResult:
    """Run analytics and return a typed :class:`~brain_sim.analytics_core.AnalyticsResult`.

    Accepts either a live simulation object or a :class:`~brain_sim.analytics_core.SimulationData`.
    """

    if isinstance(sim_or_data, SimulationData):
        data = sim_or_data
    else:
        data = SimulationData.from_sim(sim_or_data)

    cfg = config or AnalyticsConfig.defaults()
    metrics = cfg.metrics
    overrides = cfg.params
    return run_analytics(data, metrics=metrics, overrides=overrides, schema_version="2.0")


def run_all_analytics(sim_or_data, config: Optional[AnalyticsConfig] = None) -> Dict[str, Any]:
    """Backwards compatible analytics entry point.

    Returns a JSON-serializable dict (new schema) while allowing callers to
    attach additional keys.
    """

    res = run_all_analytics_result(sim_or_data, config=config)

    # If this is a live simulation object, stash the typed result for downstream
    # plotting and GUI usage.
    if not isinstance(sim_or_data, SimulationData):
        try:
            setattr(sim_or_data, "analytics_result_obj", res)
        except Exception:
            pass

    return res.to_dict()


def available_metrics() -> Sequence[Mapping[str, Any]]:
    """Return registry metadata for GUI/CLI enumeration."""

    return list_metrics()


def save_analytics_outputs(result: AnalyticsResult, out_dir) -> None:
    """Convenience wrapper used by CLI code."""

    save_analytics(result, out_dir)
