"""Methods-grade metric schema export.

Writes ``metrics_schema.json`` into each run folder.

The schema documents BOTH:
- analytics registry metrics (plugin-style metrics in the analytics panel)
- core time-series signals present in ``records.npz`` / ``metrics.npz``

This is designed to answer reviewer questions like:
"What is this metric? What are its units? What smoothing was applied?".
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from brain_sim.io.safe_np import safe_np_load


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_read_json(path: Path) -> Optional[dict]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def _core_signal_registry() -> Dict[str, Dict[str, Any]]:
    """Schematic documentation for common run signals."""

    return {
        "anxiety_index": {
            "definition": "Unitless heuristic proxy of anxiety-like state (arbitrary units).",
            "units": "a.u.",
            "windowing": "Computed per-step; optional smoothing may be applied in plotting.",
            "limitations": "Schematic proxy; not a clinical measure and not validated against biology.",
            "expected_ranges": {"typical": [0.0, 1.0]},
            "references": [],
        },
        "amy_rate_hz": {
            "definition": "Mean firing rate of the amygdala population.",
            "units": "Hz",
            "windowing": "Computed per dt; optionally binned for analytics.",
            "limitations": "Rates depend on neuron_scale and model parameters; schematic.",
            "expected_ranges": {"schematic": [0.0, 200.0]},
            "references": [],
        },
        "pfc_rate_hz": {
            "definition": "Mean firing rate of the prefrontal cortex population.",
            "units": "Hz",
            "windowing": "Computed per dt; optionally binned for analytics.",
            "limitations": "Rates depend on neuron_scale and model parameters; schematic.",
            "expected_ranges": {"schematic": [0.0, 200.0]},
            "references": [],
        },
        "questionnaire_proxy": {
            "definition": "Unitless proxy score intended to resemble a questionnaire-like readout.",
            "units": "a.u.",
            "windowing": "Computed per-step; often summarized over a window.",
            "limitations": "Schematic and not clinically interpretable.",
            "expected_ranges": None,
            "references": [],
        },
    }


def _normalize_registry_metric(meta: Any) -> Dict[str, Any]:
    definition = (getattr(meta, "definition", "") or "").strip() or (getattr(meta, "description", "") or "").strip()
    limitations = (getattr(meta, "limitations", "") or "").strip() or "Schematic metric; interpret qualitatively."
    units = (getattr(meta, "units", "") or "").strip()
    windowing = (getattr(meta, "windowing", "") or "").strip() or "See metric parameters (bin/window) when applicable."
    expected_ranges = getattr(meta, "expected_ranges", None)
    references = list(getattr(meta, "references", None) or [])
    completeness = "complete" if (definition and limitations and units) else "partial"

    params: Dict[str, Any] = {}
    for k, spec in (getattr(meta, "param_specs", None) or {}).items():
        try:
            params[str(k)] = {
                "key": getattr(spec, "key", str(k)),
                "label": getattr(spec, "label", str(k)),
                "units": getattr(spec, "units", ""),
                "help": getattr(spec, "help", ""),
                "type": getattr(spec, "type", "auto"),
                "min": getattr(spec, "min", None),
                "max": getattr(spec, "max", None),
                "step": getattr(spec, "step", None),
                "choices": getattr(spec, "choices", None),
            }
        except Exception:
            params[str(k)] = {"key": str(k), "label": str(k)}

    return {
        "name": str(getattr(meta, "name", "")),
        "level": str(getattr(meta, "level", "")),
        "description": str(getattr(meta, "description", "") or ""),
        "definition": definition,
        "units": units,
        "windowing": windowing,
        "limitations": limitations,
        "expected_ranges": expected_ranges,
        "references": references,
        "completeness": completeness,
        "default_config": dict(getattr(meta, "default_config", {}) or {}),
        "params": params,
    }


def write_metrics_schema(run_dir: str | Path, *, selected_registry_metrics: Optional[List[str]] = None) -> Path:
    """Write `metrics_schema.json` into `run_dir`.

    If selection is not provided, it is inferred from `analytics_config_used.json`
    if available; otherwise all registry metrics are marked selected.
    """

    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)

    used_files: List[str] = []

    if selected_registry_metrics is None:
        cfg_used = _safe_read_json(out / "analytics_config_used.json")
        if cfg_used and isinstance(cfg_used.get("metrics"), list):
            selected_registry_metrics = [str(m) for m in cfg_used.get("metrics")]
            used_files.append("analytics_config_used.json")

    # Ensure metric registrations are loaded.
    from .. import analytics_metrics as _analytics_metrics  # noqa: F401
    from ..analytics_registry import ANALYTICS_META

    all_names = sorted([str(k) for k in ANALYTICS_META.keys()])
    sel = set([str(x) for x in (selected_registry_metrics or all_names)])
    registry_entries: List[Dict[str, Any]] = []
    for name in all_names:
        meta = ANALYTICS_META.get(name)
        if meta is None:
            continue
        entry = _normalize_registry_metric(meta)
        entry["selected"] = bool(name in sel)
        registry_entries.append(entry)

    # Core signals present in the run artifacts
    core_known = _core_signal_registry()
    core_present: List[str] = []
    try:
        for fname in ("records.npz", "metrics.npz"):
            p = out / fname
            if not p.exists():
                continue
            with safe_np_load(p) as z:
                core_present.extend([str(k) for k in z.files])
            used_files.append(fname)
    except Exception as e:  # noqa: BLE001
        # Best-effort; schema export must not block.
        from brain_sim.logger import logger as _log

        _log.warning("Failed to enumerate core signals for metrics_schema.json: %s", e)

    core_present = sorted(list(dict.fromkeys([k for k in core_present if k not in ("t", "step")])) )
    core_entries: List[Dict[str, Any]] = []
    for k in core_present:
        base = dict(core_known.get(k, {}))
        if not base:
            base = {
                "definition": "(Not documented yet) Auto-discovered output signal.",
                "units": "",
                "windowing": "Per-step time series unless otherwise noted.",
                "limitations": "Undocumented signal; interpret cautiously.",
                "expected_ranges": None,
                "references": [],
            }
        core_entries.append({"name": k, **base, "completeness": "complete" if base.get("units") else "partial"})

    schema = {
        "schema_version": "1.0",
        "created_utc": _utc_now_iso(),
        "disclaimer": "This registry documents schematic simulation outputs and analytics metrics; it is not clinical inference.",
        "registry_metrics": registry_entries,
        "core_signals": core_entries,
        "inputs_used": sorted(list(dict.fromkeys([u for u in used_files if u]))),
    }

    path = out / "metrics_schema.json"
    path.write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
    return path
