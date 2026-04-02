"""Central analytics execution entry points.

This module orchestrates metric execution and merges outputs into a typed
:class:`~brain_sim.analytics_core.AnalyticsResult`.

It is separate from :mod:`brain_sim.analytics` which provides backwards
compatible wrappers for the legacy API used by the CLI/GUI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .analytics_config import AnalyticsConfig
from .analytics_core import AnalyticsResult, MetricBundle, SimulationData
from .analytics_registry import ANALYTICS_META, ANALYTICS_REGISTRY

# Ensure metric registrations are loaded even if callers import this module
# directly (e.g. CLI analysis tools or unit tests).
from . import analytics_metrics as _analytics_metrics  # noqa: F401


def run_analytics(
    data: SimulationData,
    *,
    schema_version: int | None = None,
    metrics: Optional[Sequence[str]] = None,
    overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    config: Optional[AnalyticsConfig] = None,
) -> AnalyticsResult:
    """Run a configurable set of metrics on the given :class:`SimulationData`.

    Notes
    -----
    ``schema_version`` is accepted for compatibility with older callers and is
    currently not used by the runner.

    Parameters
    ----------
    data:
        Snapshot of simulation outputs.
    metrics:
        Metric names to run. If None, uses ``config.metrics``; if that is also
        None, runs *all* registered metrics.
    overrides:
        Per-metric config overrides (merged over defaults).
    config:
        Optional :class:`AnalyticsConfig`. If provided, its per-metric params are
        merged with ``overrides``.
    """

    # Lazy-import to ensure registry side-effects happen even if callers import
    # only the runner.
    from . import analytics_metrics  # noqa: F401

    if config is None:
        config = AnalyticsConfig()

    names: List[str]
    if metrics is not None:
        names = list(metrics)
    elif config.metrics is not None:
        names = list(config.metrics)
    else:
        names = sorted(ANALYTICS_REGISTRY.keys())

    merged_overrides: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in config.params.items()}
    if overrides:
        for k, v in overrides.items():
            merged_overrides.setdefault(k, {}).update(dict(v))

    # Base result with provenance.
    result = AnalyticsResult(
        schema_version=AnalyticsResult.DEFAULT_SCHEMA_VERSION,
        sim_metadata=data.sim_metadata(),
    )

    for name in names:
        if name not in ANALYTICS_REGISTRY:
            raise KeyError(f"Unknown analytics metric: {name!r}")

        fn = ANALYTICS_REGISTRY[name]
        meta = ANALYTICS_META.get(name)
        default_cfg = dict(meta.default_config) if meta is not None else {}
        cfg = dict(default_cfg)
        cfg.update(merged_overrides.get(name, {}))

        out = fn(data, cfg)
        bundle = MetricBundle.from_any(name, out)
        result.merge(bundle)

    return result


def run_all_analytics(
    sim_or_data: Any,
    config: Optional[AnalyticsConfig] = None,
    *,
    return_object: bool = False,
) -> Any:
    """Backwards-compatible entry point used by the simulation/CLI/GUI.

    Historically this returned a plain dict which was JSON-serializable.

    New behavior:
    - By default returns a plain dict (``AnalyticsResult.to_dict()``).
    - If ``return_object=True``, returns the typed :class:`AnalyticsResult`.
    """

    if isinstance(sim_or_data, SimulationData):
        data = sim_or_data
    else:
        data = SimulationData.from_sim(sim_or_data)

    res = run_analytics(data, config=config)

    # Convenience: attach object to live simulation for GUI power-users.
    try:
        if not isinstance(sim_or_data, SimulationData):
            setattr(sim_or_data, "analytics_result_obj", res)
    except Exception:
        pass

    return res if return_object else res.to_dict()


def list_metrics() -> List[dict]:
    """Return registry metadata, suitable for GUI/CLI enumeration."""

    # Ensure registry is populated.
    from . import analytics_metrics  # noqa: F401

    out: List[dict] = []
    for name in sorted(ANALYTICS_REGISTRY.keys()):
        meta = ANALYTICS_META.get(name)
        out.append(
            {
                "name": name,
                "level": meta.level if meta else "unknown",
                "description": meta.description if meta else "",
                "default_config": meta.default_config if meta else {},
            }
        )
    return out
