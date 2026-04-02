"""Analytics core types and IO-friendly data abstractions.

This module intentionally contains *no plotting* and keeps dependencies minimal
(NumPy + stdlib only). It defines:

* A versioned, typed :class:`AnalyticsResult` data model.
* A :class:`SimulationData` snapshot abstraction that decouples analytics from
  the live simulation object.
* Helpers for (de)serialization and provenance.

The public entry points used by the rest of the codebase remain in
``brain_sim.analytics`` which wraps these types for backwards compatibility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import hashlib
import json

import numpy as np

from brain_sim.io.safe_np import safe_np_load


SchemaLevel = Literal["simple", "intermediate", "advanced"]


class AnalyticsUnavailable(RuntimeError):
    """Raised when a metric cannot be computed due to missing required data."""


def stable_config_hash(obj: Any) -> str:
    """Compute a stable SHA256 hash for a JSON-serializable object.

    If the object cannot be JSON-serialized, the fallback is ``repr(obj)``.
    """
    try:
        payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    except Exception:
        payload = repr(obj).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_hash_dict(obj: Any) -> str:
    """Backward-compatible alias for older aggregation code.

    Historically, aggregation utilities imported ``_stable_hash_dict``.
    The new analytics core uses :func:`stable_config_hash`.
    """
    return stable_config_hash(obj)


@dataclass(frozen=True)
class RegionMetric:
    """A scalar metric per region.

    The ``values`` mapping uses *region_name -> scalar*.
    """

    name: str
    unit: str
    values: Dict[str, float]
    level: SchemaLevel
    description: str


@dataclass(frozen=True)
class TimeSeriesMetric:
    """A time-series metric defined on an explicit time vector."""

    name: str
    unit: str
    t: List[float]
    values: List[float]
    description: str


@dataclass(frozen=True)
class MatrixMetric:
    """A labeled matrix metric (e.g., region x region correlation matrix)."""

    name: str
    unit: str
    labels: List[str]
    values: List[List[float]]
    level: SchemaLevel
    description: str


@dataclass(frozen=True)
class EffectMetric:
    """A scalar metric comparing two time windows (baseline vs treatment/post)."""

    name: str
    unit: str
    value: float
    baseline_window: Tuple[float, float]
    post_window: Tuple[float, float]
    description: str


@dataclass
class MetricBundle:
    """A metric function may return multiple outputs.

    ``run_analytics`` merges bundles produced by individual metric functions.
    """

    region_metrics: Dict[str, RegionMetric] = field(default_factory=dict)
    time_series: Dict[str, TimeSeriesMetric] = field(default_factory=dict)
    matrices: Dict[str, MatrixMetric] = field(default_factory=dict)
    treatment_effects: Dict[str, EffectMetric] = field(default_factory=dict)
    misc: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_any(cls, metric_name: str, out: Any) -> "MetricBundle":
        """Normalize arbitrary metric outputs into a :class:`MetricBundle`.

        A metric function may return:
        - a :class:`MetricBundle` (already normalized)
        - a single dataclass (RegionMetric / TimeSeriesMetric / MatrixMetric / EffectMetric)
        - an arbitrary JSON-serializable object (stored under ``misc``)

        This makes the registry flexible while keeping a typed top-level result.
        """

        if out is None:
            return cls()
        if isinstance(out, MetricBundle):
            return out
        if isinstance(out, RegionMetric):
            return cls(region_metrics={metric_name: out})
        if isinstance(out, TimeSeriesMetric):
            return cls(time_series={metric_name: out})
        if isinstance(out, MatrixMetric):
            return cls(matrices={metric_name: out})
        if isinstance(out, EffectMetric):
            return cls(treatment_effects={metric_name: out})
        # Fallback: stash into misc under the metric name.
        return cls(misc={metric_name: out})


@dataclass
class AnalyticsResult:
    """Top-level analytics output.

    Notes
    -----
    - ``schema_version`` allows for forwards-compatible changes.
    - ``sim_metadata`` is intentionally flexible for provenance. It must contain
      at least: seed, dt, duration, neuron_scale, and config_hash when available.
    """

    # Bump when changing the serialized AnalyticsResult schema.
    DEFAULT_SCHEMA_VERSION: ClassVar[str] = "2.0"

    sim_metadata: Dict[str, Any]
    schema_version: str = "2.0"
    region_metrics: Dict[str, RegionMetric] = field(default_factory=dict)
    time_series: Dict[str, TimeSeriesMetric] = field(default_factory=dict)
    matrices: Dict[str, MatrixMetric] = field(default_factory=dict)
    treatment_effects: Dict[str, EffectMetric] = field(default_factory=dict)
    misc: Dict[str, Any] = field(default_factory=dict)

    def merge(self, bundle: MetricBundle) -> None:
        """Merge a :class:`MetricBundle` into this result in-place."""

        self.region_metrics.update(bundle.region_metrics)
        self.time_series.update(bundle.time_series)
        self.matrices.update(bundle.matrices)
        self.treatment_effects.update(bundle.treatment_effects)
        # Misc may contain nested dicts; merge shallowly to avoid surprising overwrites.
        for k, v in bundle.misc.items():
            if k in self.misc and isinstance(self.misc.get(k), dict) and isinstance(v, dict):
                self.misc[k].update(v)
            else:
                self.misc[k] = v

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain nested dict suitable for JSON and tests."""

        def _serialize(obj: Any) -> Any:
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            return obj

        return {
            "schema_version": self.schema_version,
            "sim_metadata": self.sim_metadata,
            "region_metrics": {k: _serialize(v) for k, v in self.region_metrics.items()},
            "time_series": {k: _serialize(v) for k, v in self.time_series.items()},
            "matrices": {k: _serialize(v) for k, v in self.matrices.items()},
            "treatment_effects": {k: _serialize(v) for k, v in self.treatment_effects.items()},
            "misc": _serialize(self.misc),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AnalyticsResult":
        """Reconstruct an :class:`AnalyticsResult` from :meth:`to_dict` output."""
        rm = {k: RegionMetric(**v) for k, v in (d.get("region_metrics") or {}).items()}
        ts = {k: TimeSeriesMetric(**v) for k, v in (d.get("time_series") or {}).items()}
        mx = {k: MatrixMetric(**v) for k, v in (d.get("matrices") or {}).items()}
        te = {k: EffectMetric(**v) for k, v in (d.get("treatment_effects") or {}).items()}
        return cls(
            schema_version=str(d.get("schema_version", "0")),
            sim_metadata=dict(d.get("sim_metadata") or {}),
            region_metrics=rm,
            time_series=ts,
            matrices=mx,
            treatment_effects=te,
            misc=dict(d.get("misc") or {}),
        )

    
    def to_npz_payload(self) -> Dict[str, Any]:
        """Create a flat payload suitable for ``np.savez`` / ``np.savez_compressed``.

        The NPZ format is a convenience export for numeric inspection and fast loading.
        It is *not* the canonical schema (JSON is). All non-numeric metadata is stored
        as UTF-8 JSON strings.

        Keys are namespaced by metric type:
        - meta_json
        - region__<metric>__regions, region__<metric>__values, region__<metric>__meta_json
        - ts__<metric>__t, ts__<metric>__values, ts__<metric>__meta_json
        - mat__<metric>__labels, mat__<metric>__values, mat__<metric>__meta_json
        """
        import numpy as np

        payload: Dict[str, Any] = {}
        payload["schema_version"] = np.asarray([self.schema_version], dtype=object)
        payload["meta_json"] = np.asarray([json.dumps(self.sim_metadata, sort_keys=True)], dtype=object)

        for key, m in self.region_metrics.items():
            regions = list(m.values.keys())
            vals = [float(m.values[r]) for r in regions]
            payload[f"region__{key}__regions"] = np.asarray(regions, dtype=object)
            payload[f"region__{key}__values"] = np.asarray(vals, dtype=np.float32)
            payload[f"region__{key}__meta_json"] = np.asarray(
                [json.dumps({"unit": m.unit, "level": m.level, "description": m.description}, sort_keys=True)],
                dtype=object,
            )

        for key, m in self.time_series.items():
            payload[f"ts__{key}__t"] = np.asarray(m.t, dtype=np.float32)
            payload[f"ts__{key}__values"] = np.asarray(m.values, dtype=np.float32)
            payload[f"ts__{key}__meta_json"] = np.asarray(
                [json.dumps({"unit": m.unit, "description": m.description}, sort_keys=True)],
                dtype=object,
            )

        for key, m in self.matrices.items():
            payload[f"mat__{key}__labels"] = np.asarray(list(m.labels), dtype=object)
            payload[f"mat__{key}__values"] = np.asarray(m.values, dtype=np.float32)
            payload[f"mat__{key}__meta_json"] = np.asarray(
                [json.dumps({"unit": m.unit, "level": m.level, "description": m.description}, sort_keys=True)],
                dtype=object,
            )

        if self.treatment_effects:
            payload["effects_json"] = np.asarray(
                [json.dumps({k: asdict(v) for k, v in self.treatment_effects.items()}, sort_keys=True)],
                dtype=object,
            )
        if self.misc:
            payload["misc_json"] = np.asarray([json.dumps(self.misc, sort_keys=True)], dtype=object)

        return payload

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, s: str) -> "AnalyticsResult":
        return cls.from_dict(json.loads(s))

    def to_long_rows(self) -> List[Dict[str, Any]]:
        """Convert metrics to a tidy, long-form row structure.

        This is useful for CSV/Parquet exports or DataFrame ingestion.
        """
        rows: List[Dict[str, Any]] = []
        base = {
            "schema_version": self.schema_version,
            "seed": self.sim_metadata.get("seed"),
            "dt": self.sim_metadata.get("dt"),
            "duration": self.sim_metadata.get("duration"),
            "neuron_scale": self.sim_metadata.get("neuron_scale"),
            "config_hash": self.sim_metadata.get("config_hash"),
        }
        for m in self.region_metrics.values():
            for region, val in m.values.items():
                rows.append({**base, "kind": "region", "metric": m.name, "region": region, "t": None, "value": val, "unit": m.unit, "level": m.level})
        for m in self.time_series.values():
            for t, val in zip(m.t, m.values):
                rows.append({**base, "kind": "time_series", "metric": m.name, "region": None, "t": float(t), "value": float(val), "unit": m.unit, "level": None})
        for m in self.treatment_effects.values():
            rows.append({**base, "kind": "effect", "metric": m.name, "region": None, "t": None, "value": float(m.value), "unit": m.unit, "level": None})
        return rows


@dataclass
class SimulationData:
    """A snapshot of simulation outputs needed for analytics.

    This abstraction allows analytics to run on:
    - an in-memory :class:`~brain_sim.simulation.SimulationWithAnalytics`, or
    - a saved run directory on disk.

    Required fields are kept small; optional fields allow richer metrics.
    """

    spikes: np.ndarray  # shape (N, 2), columns [t, gid]
    metrics: Dict[str, Any]
    records: Optional[Dict[str, Any]]
    regions: Dict[str, Dict[str, int]]
    neuromod_history: Optional[Dict[str, Any]]
    config: Optional[Dict[str, Any]]
    run_dir: Optional[str] = None
    treatment_trace: Optional[List[Dict[str, Any]]] = None
    science_meta: Optional[Dict[str, Any]] = None
    model_version: Optional[Dict[str, Any]] = None
    priors_used: Optional[Dict[str, Any]] = None
    params_resolved: Optional[Dict[str, Any]] = None
    cell_params: Optional[Dict[str, Any]] = None
    spatial_sampling: Optional[Dict[str, Any]] = None
    stress_model: Optional[Dict[str, Any]] = None
    neuromod_model: Optional[Dict[str, Any]] = None
    neuromod_saturation_report: Optional[Dict[str, Any]] = None
    anxiety_index_model: Optional[Dict[str, Any]] = None
    anxiety_index_uncertainty: Optional[Dict[str, Any]] = None

    def sim_metadata(self) -> Dict[str, Any]:
        """Return provenance metadata for embedding into :class:`AnalyticsResult`.

        The returned dict is intentionally flexible, but it will always attempt
        to include the required provenance fields:
        seed, dt, duration, neuron_scale, and config_hash when available.
        """

        meta: Dict[str, Any] = {}
        if self.seed is not None:
            meta["seed"] = int(self.seed)
        if self.dt is not None:
            meta["dt"] = float(self.dt)
        if self.duration is not None:
            meta["duration"] = float(self.duration)
        if self.neuron_scale is not None:
            meta["neuron_scale"] = float(self.neuron_scale)

        if self.config:
            # Common locations for config hash.
            for k in ("config_hash", "hash", "run_config_hash"):
                if k in self.config:
                    meta["config_hash"] = self.config[k]
                    break
            # Preserve a small subset of run flags that frequently matter.
            for k in (
                "plasticity_enabled",
                "connectome_mode",
                "record_weights_every_steps",
                "log_every_steps",
                "physiology_time_scale",
            ):
                if k in self.config:
                    meta[k] = self.config[k]

        meta.setdefault("n_regions", int(len(self.regions) if self.regions else 0))
        meta.setdefault("n_spikes", int(self.spikes.shape[0] if isinstance(self.spikes, np.ndarray) else 0))
        if self.run_dir:
            meta["run_dir"] = self.run_dir
        return meta

    # --- Convenience accessors (small compatibility layer) ---

    def get_duration_s(self, *, default: float = 0.0) -> float:
        """Return duration in seconds (best effort).

        Metrics often need a non-optional duration. When unavailable, returns
        ``default``.
        """

        d = self.duration
        return float(d) if d is not None else float(default)

    def get_dt_s(self, *, default: float = 0.0) -> float:
        """Return dt in seconds (best effort)."""

        d = self.dt
        return float(d) if d is not None else float(default)

    @property
    def duration(self) -> Optional[float]:
        """Best-effort duration (seconds) extracted from config/records/metrics."""
        if self.config and "duration" in self.config:
            try:
                return float(self.config["duration"])
            except Exception:
                pass
        if self.records and "t" in self.records:
            t = np.asarray(self.records["t"], dtype=float)
            if t.size > 0:
                # records are sampled; use last sample + dt if available
                return float(np.max(t))
        if "t" in self.metrics:
            t = np.asarray(self.metrics["t"], dtype=float)
            if t.size > 0:
                return float(np.max(t))
        if self.spikes.size > 0:
            return float(np.max(self.spikes[:, 0]))
        return None

    @property
    def dt(self) -> Optional[float]:
        if self.config and "dt" in self.config:
            try:
                return float(self.config["dt"])
            except Exception:
                return None
        return None

    @property
    def seed(self) -> Optional[int]:
        if self.config and "seed" in self.config and self.config["seed"] is not None:
            try:
                return int(self.config["seed"])
            except Exception:
                return None
        return None

    @property
    def neuron_scale(self) -> Optional[float]:
        if self.config and "neuron_scale" in self.config:
            try:
                return float(self.config["neuron_scale"])
            except Exception:
                return None
        return None

    def gid_to_region(self) -> Tuple[np.ndarray, List[str]]:
        """Return (edges, labels) for fast gid->region lookup.

        Edges define half-open intervals [edge[i], edge[i+1]) mapping to labels[i].
        """
        items = []
        for name, info in self.regions.items():
            off = int(info.get("global_offset", 0))
            n = int(info.get("neuron_count", 0))
            if n <= 0:
                continue
            items.append((off, off + n, name))
        items.sort(key=lambda x: x[0])
        if not items:
            return np.asarray([0, 0], dtype=int), []
        edges = [items[0][0]]
        labels = []
        for lo, hi, nm in items:
            if lo != edges[-1]:
                edges.append(lo)
                labels.append("_gap_")
            edges.append(hi)
            labels.append(nm)
        return np.asarray(edges, dtype=int), labels

    @classmethod
    def from_sim(cls, sim: Any) -> "SimulationData":
        """Extract data from an in-memory simulation object."""
        spikes_list = getattr(sim, "spikes", []) or []
        spikes = np.asarray(spikes_list, dtype=float)
        if spikes.ndim == 1 and spikes.size == 0:
            spikes = spikes.reshape(0, 2)
        if spikes.ndim != 2 or spikes.shape[1] != 2:
            # Accept empty spikes list or malformed spikes; coerce to empty.
            spikes = np.zeros((0, 2), dtype=float)

        metrics_raw = getattr(sim, "metrics", {}) or {}
        metrics = {k: np.asarray(v) for k, v in metrics_raw.items()}

        rec_raw = getattr(sim, "records", None)
        records = None
        if isinstance(rec_raw, dict) and rec_raw:
            records = {k: np.asarray(v) for k, v in rec_raw.items()}

        regions_raw = getattr(sim, "regions", {}) or {}
        regions: Dict[str, Dict[str, int]] = {}
        for region_name, region in regions_raw.items():
            regions[str(region_name)] = {
                "global_offset": int(getattr(region, "global_offset", 0)),
                "neuron_count": int(getattr(region, "neuron_count", 0)),
            }

        nm = getattr(sim, "neuromodulators", None)
        nm_hist = None
        if nm is not None and hasattr(nm, "history"):
            try:
                nm_hist = dict(getattr(nm, "history"))
            except Exception:
                nm_hist = None

        # Minimal config/provenance snapshot from the sim.
        cfg: Dict[str, Any] = {
            "seed": getattr(sim, "seed", None),
            "dt": getattr(sim, "dt", None),
            "duration": getattr(sim, "duration", None),
            "neuron_scale": getattr(sim, "neuron_scale", None),
            "plasticity_enabled": getattr(sim, "plasticity_enabled", None),
            "record_weights_every_steps": getattr(sim, "record_weights_every_steps", None),
            "log_every_steps": getattr(sim, "log_every_steps", None),
            "physiology_time_scale": getattr(sim, "physiology_time_scale", None),
            "connectome_mode": getattr(sim, "connectome_mode", None),
        }
        # Some runs may attach a config_hash already.
        cfg_hash = getattr(sim, "config_hash", None)
        if cfg_hash is not None:
            cfg["config_hash"] = str(cfg_hash)

        return cls(
            spikes=spikes,
            metrics=metrics,
            records=records,
            regions=regions,
            neuromod_history=nm_hist,
            config=cfg,
        )

    @classmethod
    def from_run_dir(cls, path: Union[str, Path]) -> "SimulationData":
        """Load data from a completed run directory on disk."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(str(p))

        spikes_path = p / "spikes.npy"
        if spikes_path.exists():
            spikes = np.asarray(safe_np_load(spikes_path), dtype=float)
            if spikes.ndim == 1 and spikes.size == 0:
                spikes = spikes.reshape(0, 2)
        else:
            spikes = np.zeros((0, 2), dtype=float)

        metrics_path = p / "metrics.npz"
        if not metrics_path.exists():
            raise FileNotFoundError(str(metrics_path))
        with safe_np_load(metrics_path) as mpz:
            metrics = {k: mpz[k] for k in mpz.files}

        records = None
        rec_path = p / "records.npz"
        if rec_path.exists():
            with safe_np_load(rec_path) as rpz:
                records = {k: rpz[k] for k in rpz.files}

        regions: Dict[str, Dict[str, int]] = {}
        regions_path = p / "regions.json"
        if regions_path.exists():
            regions = json.loads(regions_path.read_text(encoding="utf-8"))

        # Config/provenance: merge env.json + run_summary.json if present.
        cfg: Dict[str, Any] = {}
        env_path = p / "env.json"
        if env_path.exists():
            try:
                cfg.update(json.loads(env_path.read_text(encoding="utf-8")))
            except Exception:
                pass

        summary_path = p / "run_summary.json"
        if summary_path.exists():
            try:
                summ = json.loads(summary_path.read_text(encoding="utf-8"))
                run = summ.get("run", {})
                if isinstance(run, dict):
                    cfg.update(run)
                if "severity" in summ:
                    cfg["severity"] = summ.get("severity")
                if "treatment" in summ:
                    cfg["treatment"] = summ.get("treatment")
            except Exception:
                pass

        # Neuromod history is not currently saved as a standalone file.
        nm_hist = None

        # Treatment trace is optional.
        tr = None
        trace_path = p / "treatment_trace.csv"
        if trace_path.exists():
            try:
                import csv

                with trace_path.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows: List[Dict[str, Any]] = []
                    for r in reader:
                        row: Dict[str, Any] = dict(r)
                        # Convert a few known numeric fields.
                        for k in ["time_phys_s", "dose_amount", "A_gut", "A_central", "C", "engagement", "neuromod_gate_boost"]:
                            if k in row and row[k] not in (None, ""):
                                try:
                                    row[k] = float(row[k])
                                except Exception:
                                    pass
                        for k in ["therapy_active"]:
                            if k in row and isinstance(row[k], str):
                                row[k] = row[k].strip().lower() in ("1", "true", "yes")
                        rows.append(row)
                    tr = rows
            except Exception:
                tr = None

        # New run-level artifacts (optional for backwards compatibility)
        sci_meta = None
        mv = None
        pri = None
        prm = None
        cp = None
        ss = None
        sm = None
        nmm = None
        nmsr = None
        aim = None
        aiu = None
        for fname, var in (
            ("science_meta.json", "sci_meta"),
            ("model_version.json", "mv"),
            ("priors_used.json", "pri"),
            ("params_resolved.json", "prm"),
            ("cell_params.json", "cp"),
            ("spatial_sampling.json", "ss"),
            ("stress_model.json", "sm"),
            ("neuromod_model.json", "nmm"),
            ("neuromod_saturation_report.json", "nmsr"),
            ("anxiety_index_model.json", "aim"),
            ("anxiety_index_uncertainty.json", "aiu"),
        ):
            fp = p / fname
            if fp.exists():
                try:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    if var == "sci_meta":
                        sci_meta = obj
                    elif var == "mv":
                        mv = obj
                    elif var == "pri":
                        pri = obj
                    elif var == "prm":
                        prm = obj
                    elif var == "cp":
                        cp = obj
                    elif var == "ss":
                        ss = obj
                    elif var == "sm":
                        sm = obj
                    elif var == "nmm":
                        nmm = obj
                    elif var == "nmsr":
                        nmsr = obj
                    elif var == "aim":
                        aim = obj
                    elif var == "aiu":
                        aiu = obj
                except Exception:
                    pass

        return cls(
            spikes=spikes,
            metrics=metrics,
            records=records,
            regions=regions,
            neuromod_history=nm_hist,
            config=cfg or None,
            run_dir=str(p),
            treatment_trace=tr,
            science_meta=sci_meta,
            model_version=mv,
            priors_used=pri,
            params_resolved=prm,
            cell_params=cp,
            spatial_sampling=ss,
            stress_model=sm,
            neuromod_model=nmm,
            neuromod_saturation_report=nmsr,
            anxiety_index_model=aim,
            anxiety_index_uncertainty=aiu,
        )
