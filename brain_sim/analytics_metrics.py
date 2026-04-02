"""Registered analytics metrics.

Each metric accepts a :class:`~brain_sim.analytics_core.SimulationData` snapshot
and a per-metric config mapping.

Metrics should be pure (no plotting / no filesystem IO) and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .analytics_core import (
    EffectMetric,
    MatrixMetric,
    MetricBundle,
    RegionMetric,
    SimulationData,
    TimeSeriesMetric,
)
from .analytics_registry import register_metric


# -------------------------
# Helpers
# -------------------------


def _infer_duration_s(data: SimulationData) -> float:
    dur = data.get_duration_s()
    if dur is not None:
        return float(dur)
    # fall back to metrics t (if present)
    t = data.metrics.get("t")
    if t is not None and len(t) > 0:
        return float(np.asarray(t, dtype=float).max())
    # last resort: use spike max time
    if data.spikes.size > 0:
        return float(np.asarray(data.spikes[:, 0], dtype=float).max())
    return 0.0


def _region_masks(data: SimulationData) -> Dict[str, np.ndarray]:
    """Return boolean mask per region over spike rows."""
    if data.spikes.size == 0:
        return {k: np.zeros((0,), dtype=bool) for k in data.regions.keys()}
    gids = np.asarray(data.spikes[:, 1], dtype=np.int64)
    out: Dict[str, np.ndarray] = {}
    for name, r in data.regions.items():
        lo = int(r.get("global_offset", 0))
        n = int(r.get("neuron_count", 0))
        hi = lo + n
        out[name] = (gids >= lo) & (gids < hi) if n > 0 else np.zeros_like(gids, dtype=bool)
    return out


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3 or y.size < 3:
        return float("nan")
    n = int(min(x.size, y.size))
    x = x[:n]
    y = y[:n]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _bin_edges(dur_s: float, bin_s: float) -> np.ndarray:
    if dur_s <= 0 or bin_s <= 0:
        return np.asarray([0.0, 1.0], dtype=float)
    n = int(np.ceil(dur_s / bin_s))
    return np.linspace(0.0, dur_s, n + 1, dtype=float)


def _infer_treatment_phases(data: SimulationData) -> Optional[Dict[str, Tuple[float, float]]]:
    """Infer baseline/treatment/post windows.

    Returns a dict {"baseline": (t0, t1), "treatment": (t0, t1), "post": (t0, t1)}
    or None if no treatment timing can be inferred.
    """

    dur_s = _infer_duration_s(data)
    if dur_s <= 0:
        return None

    # Prefer explicit treatment trace if it has activity flags.
    tr = data.treatment_trace or []
    if tr:
        times = np.asarray([float(row.get("time_phys_s", row.get("time_s", row.get("time", 0.0)))) for row in tr])
        therapy_active = np.asarray([bool(row.get("therapy_active", False)) for row in tr])
        conc = np.asarray([float(row.get("C", 0.0)) for row in tr])
        active = therapy_active | (conc > 1e-9)
        if np.any(active):
            t_on = float(times[np.argmax(active)])
            t_off = float(times[np.where(active)[0][-1]])
            # Ensure windows are non-empty.
            pre = max(0.0, min(t_on, dur_s))
            post = min(dur_s, max(t_off, t_on))
            # Use 10% duration as min window when possible.
            min_w = 0.1 * dur_s
            baseline_end = max(0.0, min(pre, dur_s - 2 * min_w))
            baseline = (0.0, max(baseline_end, min_w)) if baseline_end < min_w else (0.0, baseline_end)
            treat_end = min(dur_s, max(post, baseline[1] + min_w))
            treatment = (baseline[1], treat_end)
            post_start = min(dur_s - min_w, treatment[1])
            post = (post_start, dur_s)
            return {"baseline": baseline, "treatment": treatment, "post": post}

    # If config/run_summary says treatment active but no timing, we cannot safely infer.
    cfg = data.config or {}
    treatment_cfg = cfg.get("treatment") if isinstance(cfg, dict) else None
    if isinstance(treatment_cfg, dict) and bool(treatment_cfg.get("active", False)):
        return None
    return None


# -------------------------
# SIMPLE
# -------------------------


@register_metric(
    "simple_firing_rates",
    level="simple",
    description="Mean firing rate per region (Hz per neuron).",
)
def simple_firing_rates(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    dur = float(cfg.get("duration_s", _infer_duration_s(data)))
    masks = _region_masks(data)
    values: Dict[str, float] = {}
    for region_name, r in data.regions.items():
        n = int(r.get("neuron_count", 0))
        if dur <= 0 or n <= 0:
            values[region_name] = float("nan")
            continue
        spike_n = int(np.count_nonzero(masks.get(region_name, False)))
        values[region_name] = float(spike_n / (n * dur))
    return RegionMetric(
        name="simple_firing_rates",
        unit="Hz/neuron",
        values=values,
        level="simple",
        description="Mean firing rate computed as spikes/(neurons*duration).",
    )


@register_metric(
    "simple_spike_counts",
    level="simple",
    description="Total spike count per region.",
)
def simple_spike_counts(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    masks = _region_masks(data)
    values: Dict[str, float] = {}
    for region_name in data.regions.keys():
        values[region_name] = float(np.count_nonzero(masks.get(region_name, False)))
    return RegionMetric(
        name="simple_spike_counts",
        unit="spikes",
        values=values,
        level="simple",
        description="Total spike event count within each region.",
    )


@register_metric(
    "simple_rate_distribution",
    level="simple",
    description="Per-region distribution summary of per-neuron firing rates.",
    default_config={"bins": 25, "max_neurons_per_region": 2000},
)
def simple_rate_distribution(data: SimulationData, cfg: Mapping[str, Any]) -> MetricBundle:
    """Compute per-neuron firing-rate distribution per region.

    This can be expensive for very large simulations; we cap the number of
    neurons per region via ``max_neurons_per_region`` by random sampling.

    Returns:
      - RegionMetrics for median and p90 rates
      - A misc payload containing histogram edges + counts per region
    """

    dur = float(cfg.get("duration_s", _infer_duration_s(data)))
    bins = int(cfg.get("bins", 25))
    max_neurons = int(cfg.get("max_neurons_per_region", 2000))

    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    masks = _region_masks(data)
    gids = np.asarray(data.spikes[:, 1], dtype=np.int64) if data.spikes.size else np.asarray([], dtype=np.int64)

    median_vals: Dict[str, float] = {}
    p90_vals: Dict[str, float] = {}
    std_vals: Dict[str, float] = {}
    hist_payload: Dict[str, Any] = {}

    for region_name, r in data.regions.items():
        n = int(r.get("neuron_count", 0))
        lo = int(r.get("global_offset", 0))
        if dur <= 0 or n <= 0:
            median_vals[region_name] = float("nan")
            p90_vals[region_name] = float("nan")
            std_vals[region_name] = float("nan")
            hist_payload[region_name] = {"edges": [], "counts": []}
            continue

        region_gids = np.arange(lo, lo + n, dtype=np.int64)
        if n > max_neurons:
            region_gids = rng.choice(region_gids, size=max_neurons, replace=False)

        # Count spikes per sampled neuron.
        # Vectorized counting by mapping gids to indices.
        if gids.size == 0:
            counts = np.zeros((region_gids.size,), dtype=np.int64)
        else:
            # Filter spikes in region first.
            m = masks.get(region_name)
            rg = gids[m] if m is not None else np.asarray([], dtype=np.int64)
            if rg.size == 0:
                counts = np.zeros((region_gids.size,), dtype=np.int64)
            else:
                # Map global gid to sample index; unknown gids dropped.
                idx_map = {int(g): i for i, g in enumerate(region_gids.tolist())}
                counts = np.zeros((region_gids.size,), dtype=np.int64)
                for g in rg.tolist():
                    i = idx_map.get(int(g))
                    if i is not None:
                        counts[i] += 1

        rates_hz = counts.astype(float) / dur
        median_vals[region_name] = float(np.nanmedian(rates_hz))
        p90_vals[region_name] = float(np.nanpercentile(rates_hz, 90))
        std_vals[region_name] = float(np.nanstd(rates_hz))

        edges = np.histogram_bin_edges(rates_hz, bins=bins)
        h, _ = np.histogram(rates_hz, bins=edges)
        hist_payload[region_name] = {"edges": edges.tolist(), "counts": h.tolist()}

    return MetricBundle(
        region_metrics={
            "simple_rate_median_hz": RegionMetric(
                name="simple_rate_median_hz",
                unit="Hz",
                values=median_vals,
                level="simple",
                description="Median per-neuron firing rate within each region.",
            ),
            "simple_rate_p90_hz": RegionMetric(
                name="simple_rate_p90_hz",
                unit="Hz",
                values=p90_vals,
                level="simple",
                description="90th percentile per-neuron firing rate within each region.",
            ),
            "simple_rate_std_hz": RegionMetric(
                name="simple_rate_std_hz",
                unit="Hz",
                values=std_vals,
                level="simple",
                description="Std dev of per-neuron firing rate within each region.",
            ),
        },
        misc={"simple_rate_distribution": hist_payload},
    )


# -------------------------
# INTERMEDIATE
# -------------------------


@register_metric(
    "intermediate_isi_cv",
    level="intermediate",
    description="ISI coefficient of variation (pooled spikes per region).",
)
def intermediate_isi_cv(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    values: Dict[str, float] = {}
    for region_name in data.regions.keys():
        m = masks.get(region_name)
        ts = np.sort(ts_all[m]) if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        if ts.size < 3:
            values[region_name] = float("nan")
            continue
        isis = np.diff(ts)
        mu = float(np.mean(isis))
        sd = float(np.std(isis))
        values[region_name] = float(sd / mu) if mu > 1e-12 else float("nan")
    return RegionMetric(
        name="intermediate_isi_cv",
        unit="unitless",
        values=values,
        level="intermediate",
        description="CV = std(ISI)/mean(ISI) on pooled spike train per region.",
    )


@register_metric(
    "intermediate_fano_factor",
    level="intermediate",
    description="Fano factor of binned spike counts (pooled spikes per region).",
    default_config={"bin_s": 0.05},
)
def intermediate_fano_factor(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    dur_s = float(cfg.get("duration_s", _infer_duration_s(data)))
    bin_s = float(cfg.get("bin_s", 0.05))
    edges = _bin_edges(dur_s, bin_s)
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    values: Dict[str, float] = {}
    for region_name in data.regions.keys():
        m = masks.get(region_name)
        ts = ts_all[m] if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        if ts.size < 5 or dur_s <= 0:
            values[region_name] = float("nan")
            continue
        counts, _ = np.histogram(ts, bins=edges)
        mu = float(np.mean(counts))
        var = float(np.var(counts))
        values[region_name] = float(var / mu) if mu > 1e-12 else float("nan")
    return RegionMetric(
        name="intermediate_fano_factor",
        unit="unitless",
        values=values,
        level="intermediate",
        description="Fano factor (var/mean) of pooled spike counts in fixed bins.",
    )


# -------------------------
# ADVANCED
# -------------------------


@register_metric(
    "advanced_burst_detection",
    level="advanced",
    description="Simple burst proxy: counts burst starts by ISI threshold.",
    default_config={"isi_thresh_s": 0.02, "min_spikes": 3},
)
def advanced_burst_detection(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    isi_thresh_s = float(cfg.get("isi_thresh_s", 0.02))
    min_spikes = int(cfg.get("min_spikes", 3))
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    values: Dict[str, float] = {}
    for region_name in data.regions.keys():
        m = masks.get(region_name)
        ts = np.sort(ts_all[m]) if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        if ts.size < min_spikes:
            values[region_name] = 0.0
            continue
        isis = np.diff(ts)
        in_burst = isis < isi_thresh_s
        if in_burst.size == 0:
            values[region_name] = 0.0
            continue
        burst_starts = np.where(in_burst & np.concatenate([[True], ~in_burst[:-1]]))[0]
        values[region_name] = float(burst_starts.size)
    return RegionMetric(
        name="advanced_burst_detection",
        unit="bursts",
        values=values,
        level="advanced",
        description="Counts burst starts in pooled spike train using an ISI threshold.",
    )


@register_metric(
    "advanced_spike_entropy",
    level="advanced",
    description="Entropy of binned pooled spike counts per region.",
    default_config={"bin_s": 0.05},
)
def advanced_spike_entropy(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    dur_s = float(cfg.get("duration_s", _infer_duration_s(data)))
    bin_s = float(cfg.get("bin_s", 0.05))
    edges = _bin_edges(dur_s, bin_s)
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    values: Dict[str, float] = {}
    for region_name in data.regions.keys():
        m = masks.get(region_name)
        ts = ts_all[m] if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        if ts.size < 5 or dur_s <= 0:
            values[region_name] = float("nan")
            continue
        counts, _ = np.histogram(ts, bins=edges)
        p = counts.astype(float)
        s = float(p.sum())
        if s <= 0:
            values[region_name] = 0.0
            continue
        p = p / s
        p = p[p > 0]
        values[region_name] = float(-(p * np.log2(p)).sum())

    return RegionMetric(
        name="advanced_spike_entropy",
        unit="bits",
        values=values,
        level="advanced",
        description="Shannon entropy of pooled spike-count histogram over time bins.",
    )


@register_metric(
    "advanced_synaptic_plasticity_trends",
    level="advanced",
    description="Synaptic weight and spike-count time series recorded by the simulation.",
)
def advanced_synaptic_plasticity_trends(data: SimulationData, cfg: Mapping[str, Any]) -> MetricBundle:
    t = np.asarray(data.metrics.get("t", []), dtype=float)
    step = np.asarray(data.metrics.get("step", []), dtype=float)
    mean_w = np.asarray(data.metrics.get("mean_weight", []), dtype=float)
    spike_count = np.asarray(data.metrics.get("spike_count", []), dtype=float)

    # Prefer a recorded final mean weight (if present). Otherwise compute from last sample.
    final_mean = float(mean_w[-1]) if mean_w.size else float("nan")
    legacy = {
        "t": t.tolist(),
        "step": step.tolist(),
        "mean_weight": mean_w.tolist(),
        "spike_count": spike_count.tolist(),
        "final_mean_weight": final_mean,
    }

    bundle = MetricBundle(
        time_series={
            "mean_weight": TimeSeriesMetric(
                name="mean_weight",
                unit="weight",
                t=t.tolist(),
                values=mean_w.tolist(),
                description="Mean synaptic weight as recorded in sim.metrics['mean_weight'].",
            ),
            "spike_count": TimeSeriesMetric(
                name="spike_count",
                unit="spikes/step",
                t=t.tolist(),
                values=spike_count.tolist(),
                description="Spike count per recorded step as recorded in sim.metrics['spike_count'].",
            ),
        },
        misc={"advanced_synaptic_plasticity_trends": legacy},
    )
    return bundle


@register_metric(
    "advanced_neuromodulator_correlation",
    level="advanced",
    description="Correlation between mean synaptic weight and neuromodulator traces (if available).",
)
def advanced_neuromodulator_correlation(data: SimulationData, cfg: Mapping[str, Any]) -> RegionMetric:
    mean_w = np.asarray(data.metrics.get("mean_weight", []), dtype=float)
    hist = data.neuromod_history or {}
    out: Dict[str, float] = {}
    for k, series in hist.items():
        # series is list[(t, v)] or Nx2 array
        arr = np.asarray(series, dtype=float)
        if arr.size == 0:
            out[str(k)] = float("nan")
            continue
        ys = arr[:, 1] if arr.ndim == 2 else arr
        out[str(k)] = _safe_corr(mean_w, ys)
    return RegionMetric(
        name="advanced_neuromodulator_correlation",
        unit="corr",
        values=out,
        level="advanced",
        description="Pearson correlation of mean_weight with each neuromodulator history trace.",
    )


@register_metric(
    "advanced_region_noise_correlation",
    level="advanced",
    description="Correlation matrix of region-pooled binned spike counts.",
    default_config={"bin_s": 0.05, "max_regions": 32},
)
def advanced_region_noise_correlation(data: SimulationData, cfg: Mapping[str, Any]) -> MatrixMetric:
    dur_s = float(cfg.get("duration_s", _infer_duration_s(data)))
    bin_s = float(cfg.get("bin_s", 0.05))
    max_regions = int(cfg.get("max_regions", 32))
    edges = _bin_edges(dur_s, bin_s)

    names = sorted(list(data.regions.keys()))[:max_regions]
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    if dur_s <= 0 or len(names) == 0:
        return MatrixMetric(
            name="advanced_region_noise_correlation",
            unit="corr",
            labels=names,
            values=[[float("nan") for _ in names] for _ in names],
            level="advanced",
            description="Region-pooled spike-count correlations (unavailable: missing duration or regions).",
        )

    # Build region-pooled counts time series.
    X = []
    for rn in names:
        m = masks.get(rn)
        ts = ts_all[m] if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        counts, _ = np.histogram(ts, bins=edges)
        X.append(counts.astype(float))
    M = np.stack(X, axis=0) if X else np.zeros((0, 0), dtype=float)

    if M.shape[1] < 3:
        corr = np.full((len(names), len(names)), np.nan, dtype=float)
    else:
        # np.corrcoef expects variables in rows.
        corr = np.corrcoef(M)
    return MatrixMetric(
        name="advanced_region_noise_correlation",
        unit="corr",
        labels=names,
        values=corr.tolist(),
        level="advanced",
        description=(
            "Functional connectivity (Pearson correlation; undirected; not causal) of region-pooled binned spike counts. "
            "Common input/global signal can inflate correlations; see functional_connectivity confound report if available."
        ),
    )


@register_metric(
    "functional_connectivity",
    level="advanced",
    description="Functional connectivity with confound checks and optional lagged view.",
    default_config={
        "bin_s": 0.05,
        "max_regions": 32,
        "method": "correlation",  # or "lagged"
        "max_lag_s": 0.2,
        "global_signal_removal": False,
    },
)
def functional_connectivity(data: SimulationData, cfg: Mapping[str, Any]) -> MetricBundle:
    """Functional connectivity (correlation; not causal) + confound diagnostics.

    Returns a MatrixMetric plus misc metadata (confounds, preprocessing, method).
    """

    from .functional_connectivity import compute_functional_connectivity, region_binned_counts

    bin_s = float(cfg.get("bin_s", 0.05))
    max_regions = int(cfg.get("max_regions", 32))
    method = str(cfg.get("method", "correlation"))
    max_lag_s = float(cfg.get("max_lag_s", 0.2))
    gsr = bool(cfg.get("global_signal_removal", False))

    labels, M = region_binned_counts(data, bin_s=bin_s, max_regions=max_regions)
    out = compute_functional_connectivity(
        labels,
        M,
        method=method,
        bin_s=bin_s,
        global_signal_removal=gsr,
        max_lag_s=max_lag_s,
    )

    fc = np.asarray(out.get("fc_matrix", np.zeros((0, 0))), dtype=float)
    mm = MatrixMetric(
        name="functional_connectivity",
        unit="corr",
        labels=list(labels),
        values=fc.tolist() if fc.size else [[float("nan") for _ in labels] for _ in labels],
        level="advanced",
        description="Functional connectivity (correlation; undirected; not causal). Includes confound checks.",
    )

    b = MetricBundle(matrices={"functional_connectivity": mm})
    b.misc["functional_connectivity_meta"] = {
        "method": out.get("method"),
        "bin_s": float(bin_s),
        "max_lag_s": float(max_lag_s),
        "preprocessing": out.get("preprocessing"),
        "confounds": out.get("confounds"),
        "lag_s": (np.asarray(out.get("lag_s"), dtype=float).tolist() if out.get("lag_s") is not None else None),
        "disclaimer": out.get("disclaimer"),
    }
    return b


@register_metric(
    "advanced_region_ccg",
    level="advanced",
    description="Cross-correlogram between two regions using binned pooled activity.",
    default_config={"region_a": "CeA", "region_b": "mPFC", "bin_s": 0.01, "max_lag_s": 0.2},
)
def advanced_region_ccg(data: SimulationData, cfg: Mapping[str, Any]) -> TimeSeriesMetric:
    dur_s = float(cfg.get("duration_s", _infer_duration_s(data)))
    region_a = str(cfg.get("region_a", "CeA"))
    region_b = str(cfg.get("region_b", "mPFC"))
    bin_s = float(cfg.get("bin_s", 0.01))
    max_lag_s = float(cfg.get("max_lag_s", 0.2))

    if region_a not in data.regions or region_b not in data.regions or dur_s <= 0:
        return TimeSeriesMetric(
            name="advanced_region_ccg",
            unit="corr",
            t=[],
            values=[],
            description="CCG unavailable (missing regions or duration).",
        )

    edges = _bin_edges(dur_s, bin_s)
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    def binned(rn: str) -> np.ndarray:
        m = masks.get(rn)
        ts = ts_all[m] if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        c, _ = np.histogram(ts, bins=edges)
        return c.astype(float)

    xa = binned(region_a)
    xb = binned(region_b)
    if xa.size < 3 or xb.size < 3:
        return TimeSeriesMetric(
            name="advanced_region_ccg",
            unit="corr",
            t=[],
            values=[],
            description="CCG unavailable (insufficient bins).",
        )

    # Normalize (z-score) to compute correlation-like CCG.
    xa = (xa - xa.mean()) / (xa.std() + 1e-12)
    xb = (xb - xb.mean()) / (xb.std() + 1e-12)
    max_lag_bins = int(np.ceil(max_lag_s / bin_s))
    lags = np.arange(-max_lag_bins, max_lag_bins + 1)
    vals = []
    for k in lags:
        if k < 0:
            v = float(np.mean(xa[:k] * xb[-k:]))
        elif k > 0:
            v = float(np.mean(xa[k:] * xb[:-k]))
        else:
            v = float(np.mean(xa * xb))
        vals.append(v)
    lag_s = (lags.astype(float) * bin_s).tolist()
    return TimeSeriesMetric(
        name="advanced_region_ccg",
        unit="corr",
        t=lag_s,
        values=vals,
        description=f"Binned CCG between {region_a} and {region_b} (z-scored counts).",
    )


@register_metric(
    "treatment_effects_basic",
    level="advanced",
    description="Treatment-aware deltas for key recorded indices (if treatment timing is available).",
    default_config={"baseline_key": "anxiety_index", "post_key": "anxiety_index"},
)
def treatment_effects_basic(data: SimulationData, cfg: Mapping[str, Any]) -> MetricBundle:
    phases = _infer_treatment_phases(data)
    if phases is None:
        return MetricBundle(misc={"treatment_effects_basic": {"available": False}})

    rec = data.records or {}
    t = np.asarray(rec.get("t", []), dtype=float)
    if t.size == 0:
        return MetricBundle(misc={"treatment_effects_basic": {"available": False, "reason": "missing records.t"}})

    key = str(cfg.get("baseline_key", "anxiety_index"))
    y = np.asarray(rec.get(key, []), dtype=float)
    if y.size != t.size:
        return MetricBundle(misc={"treatment_effects_basic": {"available": False, "reason": f"missing records.{key}"}})

    def window_mean(win: Tuple[float, float]) -> float:
        m = (t >= win[0]) & (t <= win[1])
        if not np.any(m):
            return float("nan")
        return float(np.nanmean(y[m]))

    base_win = phases["baseline"]
    post_win = phases["post"]
    base = window_mean(base_win)
    post = window_mean(post_win)
    delta = post - base
    frac = (delta / base) if np.isfinite(base) and abs(base) > 1e-12 else float("nan")

    return MetricBundle(
        treatment_effects={
            f"{key}_delta": EffectMetric(
                name=f"{key}_delta",
                unit="index",
                value=delta,
                baseline_window=list(map(float, base_win)),
                post_window=list(map(float, post_win)),
                description=f"Δ {key} (post - baseline).",
            ),
            f"{key}_fraction_change": EffectMetric(
                name=f"{key}_fraction_change",
                unit="fraction",
                value=frac,
                baseline_window=list(map(float, base_win)),
                post_window=list(map(float, post_win)),
                description=f"Fractional change in {key} (Δ/base).",
            ),
        },
        misc={"treatment_effects_basic": {"available": True, "phases": {k: list(v) for k, v in phases.items()}}},
    )
