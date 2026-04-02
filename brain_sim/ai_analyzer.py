"""Local (offline) report generator.

Produces a deterministic, heuristic-driven summary of simulation and
analytics outputs.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import math

import numpy as np

from .analytics_core import AnalyticsResult, SimulationData, MatrixMetric, RegionMetric, TimeSeriesMetric, EffectMetric


def _fmt(x: Any, *, nd: int = 3) -> str:
    try:
        if x is None:
            return "-"
        if isinstance(x, (int, np.integer)):
            return str(int(x))
        if isinstance(x, (float, np.floating)):
            if math.isnan(float(x)):
                return "NaN"
            return f"{float(x):.{nd}g}"
    except Exception:
        pass
    return str(x)


def _topk_abs_pairs(mat: np.ndarray, labels: List[str], k: int = 5) -> List[Tuple[str, str, float]]:
    n = mat.shape[0]
    out: List[Tuple[str, str, float]] = []
    # consider upper triangle only
    pairs: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            v = float(mat[i, j])
            if math.isnan(v):
                continue
            pairs.append((abs(v), i, j))
    pairs.sort(reverse=True)
    for _, i, j in pairs[:k]:
        out.append((labels[i], labels[j], float(mat[i, j])))
    return out


def generate_ai_report(
    *,
    data: Optional[SimulationData],
    result: Optional[AnalyticsResult],
    group_result: Optional[Any] = None,
    max_lines: int = 220,
) -> str:
    """Generate a deterministic, offline report.

    Parameters
    ----------
    data:
        Optional simulation snapshot (spikes/metrics/records). Used for quick
        sanity counts when present.
    result:
        AnalyticsResult for the current run. This is the primary input.
    group_result:
        Optional group aggregation object. If present, we include a small cohort
        summary, but keep it generic so this module stays decoupled.
    max_lines:
        Safety cap for UI display; report is truncated if needed.

    Returns
    -------
    str
        Markdown-like text (plain text with headings/bullets).
    """
    lines: List[str] = []
    lines.append("# Run Report (Local)\n")
    if result is None:
        lines.append("No analytics result is loaded yet.\n")
        lines.append("Run analytics on a simulation or load a run directory with analytics outputs.")
        return "\n".join(lines)

    md = result.sim_metadata or {}
    lines.append("## Provenance")
    for k in ["seed", "dt", "duration", "neuron_scale", "config_hash", "analytics_schema_version", "connectome_mode"]:
        if k in md:
            lines.append(f"- **{k}**: {_fmt(md.get(k))}")
    if data is not None:
        try:
            lines.append(f"- **spikes**: {int(getattr(data.spikes, 'shape', [0])[0])}")
        except Exception:
            pass
    lines.append("")

    # Quick highlight: anxiety index trend if present
    anx = result.time_series.get("anxiety_index") if result.time_series else None
    if isinstance(anx, TimeSeriesMetric) and anx.t and anx.values:
        y = np.asarray(anx.values, dtype=float)
        if y.size >= 2:
            y0, y1 = float(y[0]), float(y[-1])
            dy = y1 - y0
            lines.append("## High-level outcomes")
            lines.append(f"- Anxiety index: {_fmt(y0)} → {_fmt(y1)} (Δ {_fmt(dy)})")
            # rough stability: last 20%
            tail = y[int(0.8 * y.size) :]
            if tail.size > 3:
                tail_std = float(np.nanstd(tail))
                lines.append(f"- Late-phase variability (std): {_fmt(tail_std)}")
            lines.append("")

    # Region rates: pick the firing rates metric if present
    rate_metric: Optional[RegionMetric] = None
    for key in ["simple_firing_rates", "simple_region_mean_rates", "simple_rates"]:  # backward/alternate names
        rm = result.region_metrics.get(key) if result.region_metrics else None
        if isinstance(rm, RegionMetric):
            rate_metric = rm
            break

    if rate_metric is not None:
        vals = [(r, float(v)) for r, v in (rate_metric.values or {}).items()]
        vals.sort(key=lambda x: x[1], reverse=True)
        lines.append("## Region firing rates")
        if not vals:
            lines.append("- No region values available.")
        else:
            top = vals[: min(6, len(vals))]
            for r, v in top:
                lines.append(f"- **{r}**: {_fmt(v)} {rate_metric.unit}")
            if len(vals) > len(top):
                lines.append(f"- … {len(vals) - len(top)} more regions")
        lines.append("")

    # Treatment effects
    if result.treatment_effects:
        lines.append("## Treatment / phase effects")
        # show top absolute effects
        effs = []
        for name, eff in result.treatment_effects.items():
            try:
                effs.append((abs(float(eff.value)), name, eff))
            except Exception:
                continue
        effs.sort(reverse=True)
        for _, name, eff in effs[:8]:
            lines.append(
                f"- **{name}**: {_fmt(eff.value)} {eff.unit} (baseline {eff.baseline_window[0]}–{eff.baseline_window[1]}s → post {eff.post_window[0]}–{eff.post_window[1]}s)"
            )
        lines.append("")

    # Correlations matrix: pick the region correlation metric if present
    corr: Optional[MatrixMetric] = None
    for key in ["advanced_region_noise_correlation", "advanced_region_correlation", "region_corr"]:
        mx = result.matrices.get(key) if result.matrices else None
        if isinstance(mx, MatrixMetric):
            corr = mx
            break
    if corr is not None:
        try:
            mat = np.asarray(corr.values, dtype=float)
            labels = list(corr.labels)
            lines.append("## Functional coupling (region correlation)")
            if mat.size == 0 or mat.shape[0] < 2:
                lines.append("- Correlation matrix unavailable or too small.")
            else:
                top_pairs = _topk_abs_pairs(mat, labels, k=6)
                if top_pairs:
                    lines.append("Strongest couplings (|corr|):")
                    for a, b, v in top_pairs:
                        lines.append(f"- **{a} ↔ {b}**: {_fmt(v)}")
                else:
                    lines.append("- No valid correlation pairs found.")
            lines.append("")

        except Exception as e:  # noqa: BLE001
            lines.append(f"(Could not summarize correlations: {e})\n")

    # Cohort summary (generic)
    if group_result is not None:
        lines.append("## Cohort / aggregation")
        lines.append("A group aggregation result is loaded.")
        lines.append("- Use the Compare & Aggregate page to inspect means and uncertainty bands.")
        lines.append("")

    # Recommendations (deterministic heuristics)
    lines.append("## Suggested next checks")
    lines.append("- Verify spike raster for obvious artifacts (silence, runaway synchrony).")

    if rate_metric is None:
        lines.append("- Add/run **simple_firing_rates** to get per-region activity baselines.")
    if corr is None:
        lines.append("- Add/run **advanced_region_noise_correlation** to inspect functional coupling.")
    if not result.treatment_effects:
        lines.append("- If you have phases, enable treatment segmentation metrics to quantify baseline→treatment change.")

    lines.append("- Export a report bundle for reproducibility (config, analytics.json, analytics_metrics.npz, plots).")

    # Truncate for UI safety
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["", "(Report truncated for display.)"]
    return "\n".join(lines)
