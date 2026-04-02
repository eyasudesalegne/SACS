"""Multi-run aggregation utilities.

This module provides a small, NumPy-only API to aggregate scalar metrics across
multiple completed run directories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .analytics_config import AnalyticsConfig
from .analytics_core import AnalyticsResult, RegionMetric, _stable_hash_dict
from .analytics_runner import run_analytics


@dataclass
class GroupScalarSummary:
    """Summary statistics for a set of scalar values."""

    mean: float
    sem: float
    n: int


@dataclass
class GroupRegionMetric:
    """Aggregated region metric (mean + SEM) across runs."""

    name: str
    unit: str
    level: str
    description: str
    mean: Dict[str, float] = field(default_factory=dict)
    sem: Dict[str, float] = field(default_factory=dict)
    n: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "level": self.level,
            "description": self.description,
            "mean": dict(self.mean),
            "sem": dict(self.sem),
            "n": dict(self.n),
        }


@dataclass
class GroupAnalyticsResult:
    """Aggregated analytics across a cohort of runs."""

    schema_version: str
    group_metadata: Dict[str, Any]
    region_metrics: Dict[str, GroupRegionMetric] = field(default_factory=dict)
    treatment_effects: Dict[str, GroupScalarSummary] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "group_metadata": dict(self.group_metadata),
            "region_metrics": {k: v.to_dict() for k, v in self.region_metrics.items()},
            "treatment_effects": {
                k: {"mean": v.mean, "sem": v.sem, "n": v.n} for k, v in self.treatment_effects.items()
            },
        }


def aggregate_runs(
    run_dirs: List[str] | List[Path],
    config: AnalyticsConfig | None = None,
) -> GroupAnalyticsResult:
    """Aggregate analytics across multiple run directories.

    Parameters
    ----------
    run_dirs:
        List of directories containing ``spikes.npy`` / ``metrics.npz`` etc.
    config:
        AnalyticsConfig to determine which metrics to compute per run.

    Notes
    -----
    This function intentionally aggregates only *scalar* metrics:
    - :class:`~brain_sim.analytics_core.RegionMetric`
    - treatment effect scalars

    Time-series and matrices can be aggregated later with more specialized
    methods (alignment, resampling, etc.).
    """

    from .analytics_core import SimulationData

    cfg = config or AnalyticsConfig()
    run_paths = [Path(p) for p in run_dirs]

    results: List[AnalyticsResult] = []
    for p in run_paths:
        data = SimulationData.from_run_dir(p)
        results.append(run_analytics(data, config=cfg))

    # --- region metrics ---
    group_region: Dict[str, GroupRegionMetric] = {}
    # metric_name -> region -> list
    acc: Dict[str, Dict[str, List[float]]] = {}
    meta: Dict[str, RegionMetric] = {}
    for res in results:
        for mname, rm in res.region_metrics.items():
            meta.setdefault(mname, rm)
            d = acc.setdefault(mname, {})
            for region, val in rm.values.items():
                d.setdefault(region, []).append(float(val))

    for mname, per_region in acc.items():
        rm0 = meta[mname]
        grm = GroupRegionMetric(
            name=rm0.name,
            unit=rm0.unit,
            level=rm0.level,
            description=rm0.description,
        )
        for region, vals in per_region.items():
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            n = int(arr.size)
            if n == 0:
                grm.mean[region] = float("nan")
                grm.sem[region] = float("nan")
                grm.n[region] = 0
            else:
                grm.mean[region] = float(np.mean(arr))
                grm.sem[region] = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                grm.n[region] = n
        group_region[mname] = grm

    # --- treatment effects ---
    te_acc: Dict[str, List[float]] = {}
    for res in results:
        for k, eff in res.treatment_effects.items():
            te_acc.setdefault(k, []).append(float(eff.value))

    te_out: Dict[str, GroupScalarSummary] = {}
    for k, vals in te_acc.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = int(arr.size)
        if n == 0:
            te_out[k] = GroupScalarSummary(mean=float("nan"), sem=float("nan"), n=0)
        else:
            sem = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            te_out[k] = GroupScalarSummary(mean=float(np.mean(arr)), sem=sem, n=n)

    group_metadata = {
        "n_runs": len(results),
        "run_dirs": [str(p) for p in run_paths],
        "analytics_config": cfg.to_dict(),
        "config_hash": _stable_hash_dict(cfg.to_dict()),
    }

    return GroupAnalyticsResult(
        schema_version="1.0",
        group_metadata=group_metadata,
        region_metrics=group_region,
        treatment_effects=te_out,
    )
