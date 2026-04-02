"""Metric registry and plugin mechanism.

Metrics are registered by name using :func:`register_metric`.
The registry enables CLI/GUI enumeration, config-driven execution, and
backwards-compatible wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from .analytics_core import MetricBundle, SimulationData


MetricFn = Callable[[SimulationData, Mapping[str, Any]], Any]


@dataclass(frozen=True)
class MetricMeta:
    """Metadata exposed to GUIs/CLIs."""

    name: str
    level: str  # "simple" | "intermediate" | "advanced"
    default_config: Dict[str, Any]
    # Parameter specifications for UI rendering. Keys MUST match config keys.
    param_specs: Dict[str, "ParameterSpec"]
    description: str
    # Methods-grade documentation (optional but encouraged).
    definition: str = ""
    units: str = ""
    windowing: str = ""
    limitations: str = ""
    expected_ranges: Dict[str, Any] | None = None
    references: Sequence[str] | None = None
    completeness: str = "partial"  # "partial" | "complete"


@dataclass(frozen=True)
class ParameterSpec:
    """UI/validation hints for a metric parameter.

    Notes
    -----
    - ``key`` is the stable serialization key (TOML / JSON / run configs).
    - ``label``/``units``/``help`` are UI-facing.
    - Fields like ``min``/``max``/``step`` are best-effort hints; metrics should
      still validate their inputs.
    """

    key: str
    label: str
    units: str = ""
    help: str = ""
    type: str = "auto"  # "auto" | "int" | "float" | "str" | "bool" | "choice" | "json"
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: Sequence[str] | None = None
    display_format: str = ""  # e.g., "ms_if_small"
    aliases: Sequence[str] | None = None


_UNIT_TOKENS: Dict[str, str] = {
    "s": "s",
    "sec": "s",
    "ms": "ms",
    "hz": "Hz",
    "pct": "%",
    "frac": "",
}


def _pretty_label_from_key(key: str) -> tuple[str, str]:
    """Infer (label, units) from a snake_case key.

    This is a heuristic used when the metric did not provide explicit
    :class:`ParameterSpec` metadata.
    """

    # Common special cases (keeps UI crisp)
    special = {
        "bin_s": ("Bin width", "s"),
        "bin_ms": ("Bin width", "ms"),
        "max_lag_s": ("Max lag", "s"),
        "max_lag_ms": ("Max lag", "ms"),
        "ema_tau_ms": ("EMA τ", "ms"),
        "tau_ms": ("τ", "ms"),
        "region_a": ("Region A", ""),
        "region_b": ("Region B", ""),
        "global_signal_removal": ("Remove global signal", ""),
    }
    if key in special:
        return special[key]

    parts = [p for p in key.split("_") if p]
    units = ""
    if parts:
        last = parts[-1].lower()
        if last in _UNIT_TOKENS:
            units = _UNIT_TOKENS[last]
            parts = parts[:-1]

    def _cap(tok: str) -> str:
        t = tok.lower()
        if t in {"isi", "ccg", "fc", "pfc", "amy"}:
            return t.upper()
        if t == "tau":
            return "τ"
        return tok.capitalize()

    label = " ".join(_cap(p) for p in parts) if parts else key
    return label, units


def infer_param_specs(default_config: Mapping[str, Any]) -> Dict[str, ParameterSpec]:
    """Infer :class:`ParameterSpec` entries from a default_config mapping."""

    specs: Dict[str, ParameterSpec] = {}
    for k, v in (default_config or {}).items():
        label, units = _pretty_label_from_key(str(k))
        if isinstance(v, bool):
            ptype = "bool"
        elif isinstance(v, int) and not isinstance(v, bool):
            ptype = "int"
        elif isinstance(v, float):
            ptype = "float"
        elif isinstance(v, (dict, list)):
            ptype = "json"
        else:
            ptype = "str"
        specs[str(k)] = ParameterSpec(key=str(k), label=label, units=units, type=ptype)
    return specs


ANALYTICS_REGISTRY: Dict[str, MetricFn] = {}
ANALYTICS_META: Dict[str, MetricMeta] = {}


def register_metric(
    name: str,
    *,
    level: str,
    description: str = "",
    definition: str = "",
    units: str = "",
    windowing: str = "",
    limitations: str = "",
    expected_ranges: Optional[Dict[str, Any]] = None,
    references: Optional[Sequence[str]] = None,
    default_config: Optional[Dict[str, Any]] = None,
    param_specs: Optional[Mapping[str, ParameterSpec] | Sequence[ParameterSpec]] = None,
):
    """Register an analytics metric.

    Parameters
    ----------
    name:
        Unique metric identifier.
    level:
        One of "simple", "intermediate", "advanced".
    description:
        Human readable description.
    default_config:
        Default params for this metric.
    """

    def decorator(fn: MetricFn) -> MetricFn:
        if name in ANALYTICS_REGISTRY:
            raise KeyError(f"Metric already registered: {name}")
        ANALYTICS_REGISTRY[name] = fn

        defaults = dict(default_config or {})

        provided: Dict[str, ParameterSpec] = {}
        if param_specs:
            if isinstance(param_specs, Mapping):
                provided = dict(param_specs)
            else:
                provided = {p.key: p for p in param_specs}

        inferred = infer_param_specs(defaults)
        merged: Dict[str, ParameterSpec] = dict(inferred)
        merged.update(provided)

        ANALYTICS_META[name] = MetricMeta(
            name=name,
            level=str(level),
            default_config=defaults,
            param_specs=merged,
            description=str(description or (fn.__doc__ or "")).strip(),
            definition=str(definition or "").strip(),
            units=str(units or "").strip(),
            windowing=str(windowing or "").strip(),
            limitations=str(limitations or "").strip(),
            expected_ranges=dict(expected_ranges) if expected_ranges else None,
            references=list(references) if references else None,
            completeness="complete" if (definition and limitations) else "partial",
        )
        # Attach metadata for discovery in dynamic contexts.
        setattr(fn, "_analytics_meta", ANALYTICS_META[name])
        return fn

    return decorator


def list_metrics(level: str | None = None) -> list[dict]:
    """Return registry metadata, suitable for GUI/CLI enumeration."""

    out: list[dict] = []
    for name in sorted(ANALYTICS_REGISTRY.keys()):
        meta = ANALYTICS_META.get(name)
        if level is not None and meta is not None and meta.level != str(level):
            continue
        out.append(
            {
                "name": name,
                "level": meta.level if meta else "unknown",
                "description": meta.description if meta else "",
                "default_config": meta.default_config if meta else {},
            }
        )
    return out


def build_metric_config(
    metric_name: str,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge metric defaults with overrides."""

    if metric_name not in ANALYTICS_META:
        raise KeyError(f"Unknown metric: {metric_name}")
    cfg = dict(ANALYTICS_META[metric_name].default_config)
    if overrides:
        cfg.update(dict(overrides))
    return cfg


def normalize_metric_output(name: str, out: Any) -> MetricBundle:
    """Normalize a metric output into a :class:`MetricBundle`.

    Metric functions may return a single metric dataclass (RegionMetric,
    TimeSeriesMetric, MatrixMetric, EffectMetric), a MetricBundle, or an
    arbitrary JSON-serializable payload.
    """

    from .analytics_core import (
        EffectMetric,
        MatrixMetric,
        RegionMetric,
        TimeSeriesMetric,
    )

    if isinstance(out, MetricBundle):
        return out
    if isinstance(out, RegionMetric):
        return MetricBundle(region_metrics={out.name: out})
    if isinstance(out, TimeSeriesMetric):
        return MetricBundle(time_series={out.name: out})
    if isinstance(out, MatrixMetric):
        return MetricBundle(matrices={out.name: out})
    if isinstance(out, EffectMetric):
        return MetricBundle(treatment_effects={out.name: out})
    # Fallback: store as misc under metric name.
    return MetricBundle(misc={name: out})
