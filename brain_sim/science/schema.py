from __future__ import annotations

"""Scientific metadata contracts (run-level artifacts).

This module defines lightweight, versioned schemas and helper writers for
run artifacts that improve scientific transparency and reproducibility.

Design goals
------------
* Minimal dependencies (stdlib only by default).
* Forward compatible: files include explicit schema versions.
* "Truthfulness": metadata describes what signals *mean* and what they
  **do not** mean (unitless proxies, heuristic indices, etc.).
"""

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


SCIENCE_META_SCHEMA_VERSION = "1.0"
MODEL_VERSION_SCHEMA_VERSION = "1.0"
PRIORS_USED_SCHEMA_VERSION = "1.0"
PARAMS_RESOLVED_SCHEMA_VERSION = "1.0"
CELL_PARAMS_SCHEMA_VERSION = "1.0"
SPATIAL_SAMPLING_SCHEMA_VERSION = "1.0"
REGION_MASK_STATS_SCHEMA_VERSION = "1.0"
STRESS_MODEL_SCHEMA_VERSION = "1.0"
NEUROMOD_MODEL_SCHEMA_VERSION = "1.0"
NEUROMOD_SATURATION_REPORT_SCHEMA_VERSION = "1.0"

# S5
ANXIETY_INDEX_MODEL_SCHEMA_VERSION = "1.0"
ANXIETY_INDEX_UNCERTAINTY_SCHEMA_VERSION = "1.0"
ANXIETY_INDEX_COMPONENTS_SCHEMA_VERSION = "1.0"


PERSISTENT_UI_DISCLAIMER = (
    "This tool generates unitless proxies and heuristic indices intended for "
    "hypothesis exploration, not clinical inference."
)


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def default_signal_catalog() -> List[Dict[str, Any]]:
    """Canonical catalog for signals produced by this project."""

    # NOTE: Units are *model units* unless explicitly stated.
    return [
        {
            "name": "t",
            "definition": "Sample time for recorded curves.",
            "units": "s",
            "scale": "physical (simulated seconds)",
            "limitations": "Recorded at record_weights_every_steps cadence; not every dt.",
            "validation_checks": ["monotonic_non_decreasing"],
        },
        {
            "name": "anxiety_index",
            "definition": "Unitless latent-variable proxy of circuit state (non-clinical).",
            "units": "unitless",
            "scale": "heuristic (0..1-ish)",
            "limitations": "Not validated clinically; depends on heuristic mapping and model priors. See anxiety_index_model.json.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "anxiety_index_ci_lower",
            "definition": "Lower uncertainty band for anxiety index (heuristic CI).",
            "units": "unitless",
            "scale": "heuristic",
            "limitations": "CI reflects mapping sensitivity only unless otherwise documented in anxiety_index_uncertainty.json.",
            "validation_checks": ["finite"],
        },
        {
            "name": "anxiety_index_ci_upper",
            "definition": "Upper uncertainty band for anxiety index (heuristic CI).",
            "units": "unitless",
            "scale": "heuristic",
            "limitations": "CI reflects mapping sensitivity only unless otherwise documented in anxiety_index_uncertainty.json.",
            "validation_checks": ["finite"],
        },
        {
            "name": "questionnaire_proxy",
            "definition": "Unitless proxy resembling questionnaire trend (non-clinical).",
            "units": "unitless",
            "scale": "heuristic",
            "limitations": "Not a validated questionnaire score.",
            "validation_checks": ["finite"],
        },
        {
            "name": "arousal",
            "definition": "Unitless arousal proxy derived from NE/cort and rates (heuristic).",
            "units": "unitless",
            "scale": "heuristic",
            "limitations": "Not directly comparable to physiology without calibration.",
            "validation_checks": ["finite"],
        },
        {
            "name": "threat_sensitivity",
            "definition": "Unitless proxy for threat responsiveness (heuristic).",
            "units": "unitless",
            "scale": "heuristic",
            "limitations": "Depends on assumed circuit mapping.",
            "validation_checks": ["finite"],
        },
        {
            "name": "control_efficacy",
            "definition": "Unitless proxy for top-down control efficacy (heuristic).",
            "units": "unitless",
            "scale": "heuristic",
            "limitations": "Not an assessment of cognition.",
            "validation_checks": ["finite"],
        },
        {
            "name": "amy_rate_hz",
            "definition": "Mean firing-rate proxy for amygdala populations.",
            "units": "Hz",
            "scale": "model-derived",
            "limitations": "Rate estimated via EMA and coarse sampling; not validated against recordings.",
            "validation_checks": ["finite", "non_negative"],
        },
        {
            "name": "pfc_rate_hz",
            "definition": "Mean firing-rate proxy for PFC populations.",
            "units": "Hz",
            "scale": "model-derived",
            "limitations": "EMA proxy; depends on neuron_scale and bias currents.",
            "validation_checks": ["finite", "non_negative"],
        },
        {
            "name": "bnst_rate_hz",
            "definition": "Mean firing-rate proxy for BNST populations.",
            "units": "Hz",
            "scale": "model-derived",
            "limitations": "EMA proxy; coarse sampling.",
            "validation_checks": ["finite", "non_negative"],
        },
        {
            "name": "stress_proxy",
            "definition": "Stress proxy (unitless) computed from circuit activity + optional external events.",
            "units": "unitless",
            "scale": "0..1 (heuristic)",
            "limitations": "Not a measured hormone concentration; see stress_model.json.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "cort",
            "definition": "Cortisol state variable (unitless concentration proxy).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Not physiological units; depends on HPA parameterization.",
            "validation_checks": ["finite", "non_negative"],
        },
        {
            "name": "ne_tonic",
            "definition": "Norepinephrine proxy (tonic component).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Unitless proxy with heuristic kinetics; see docs/NEUROMOD_MODEL.md and neuromod_model.json.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "ne_phasic",
            "definition": "Norepinephrine proxy (phasic component).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Unitless proxy with heuristic kinetics; see docs/NEUROMOD_MODEL.md and neuromod_model.json.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "ht_tonic",
            "definition": "Serotonin proxy (tonic component).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Unitless proxy; not physiological units.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "ht_phasic",
            "definition": "Serotonin proxy (phasic component).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Unitless proxy; not physiological units.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "da_tonic",
            "definition": "Dopamine proxy (tonic component).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Unitless proxy; not physiological units.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "da_phasic",
            "definition": "Dopamine proxy (phasic component).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Unitless proxy; not physiological units.",
            "validation_checks": ["finite", "within_reasonable_range"],
        },
        {
            "name": "ne",
            "definition": "Norepinephrine state variable (unitless concentration proxy).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Not physiological units.",
            "validation_checks": ["finite", "non_negative"],
        },
        {
            "name": "ht",
            "definition": "Serotonin state variable (unitless concentration proxy).",
            "units": "unitless",
            "scale": "0..1-ish",
            "limitations": "Not physiological units.",
            "validation_checks": ["finite", "non_negative"],
        },
        {
            "name": "mean_weight",
            "definition": "Mean synaptic weight across all blocks.",
            "units": "model weight units",
            "scale": "model-derived",
            "limitations": "Aggregated across heterogeneous receptor types and routes.",
            "validation_checks": ["finite"],
        },
        {
            "name": "mean_abs_delta_weight",
            "definition": "Mean absolute deviation from initial weights across blocks.",
            "units": "model weight units",
            "scale": "model-derived",
            "limitations": "Depends on plasticity settings and recording cadence.",
            "validation_checks": ["finite", "non_negative"],
        },
    ]


def build_science_meta(*, present_signals: Iterable[str]) -> Dict[str, Any]:
    present = set(str(s) for s in present_signals)
    cat = [d for d in default_signal_catalog() if d.get("name") in present]
    return {
        "schema_version": SCIENCE_META_SCHEMA_VERSION,
        "ui_disclaimer": PERSISTENT_UI_DISCLAIMER,
        "signals": cat,
    }


def validate_science_meta(d: Mapping[str, Any]) -> None:
    if not isinstance(d, Mapping):
        raise ValueError("science_meta must be a JSON object")
    if str(d.get("schema_version", "")) != SCIENCE_META_SCHEMA_VERSION:
        raise ValueError("science_meta.schema_version mismatch")
    if "signals" not in d or not isinstance(d["signals"], list):
        raise ValueError("science_meta.signals must be a list")
    for s in d["signals"]:
        if not isinstance(s, Mapping):
            raise ValueError("science_meta.signals entries must be objects")
        for k in ("name", "definition", "units", "scale", "limitations", "validation_checks"):
            if k not in s:
                raise ValueError(f"science_meta.signals missing required key: {k}")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_science_meta(out_dir: Path, *, present_signals: Iterable[str]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = build_science_meta(present_signals=present_signals)
    validate_science_meta(meta)
    p = out_dir / "science_meta.json"
    write_json(p, meta)
    return p


def write_model_version(
    out_dir: Path,
    *,
    code_commit: str,
    package_version: str,
    schema_versions: Mapping[str, str],
    params_resolved: Mapping[str, Any],
    timestamp: str,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = {
        "schema_version": MODEL_VERSION_SCHEMA_VERSION,
        "code_commit": str(code_commit),
        "package_version": str(package_version),
        "schema_versions": dict(schema_versions),
        "params_hash": _sha256_json(params_resolved),
        "timestamp": str(timestamp),
    }
    p = out_dir / "model_version.json"
    write_json(p, model)
    return p


def validate_spatial_sampling(d: Mapping[str, Any]) -> None:
    """Lightweight validator for ``spatial_sampling.json``."""
    if not isinstance(d, Mapping):
        raise ValueError("spatial_sampling must be a JSON object")
    if str(d.get("schema_version", "")) != SPATIAL_SAMPLING_SCHEMA_VERSION:
        raise ValueError("spatial_sampling.schema_version mismatch")
    per = d.get("per_population")
    if not isinstance(per, Mapping):
        raise ValueError("spatial_sampling.per_population must be an object")
    for pop_key, v in per.items():
        if not isinstance(v, Mapping):
            raise ValueError(f"per_population[{pop_key}] must be an object")
        m = str(v.get("method", ""))
        if m not in ("centroid_gaussian", "mask_uniform", "mesh_rejection"):
            raise ValueError(f"Unknown spatial sampling method: {m}")
        for fld in ("sigma_mm", "radius_mm", "volume_mm3", "k"):
            if fld in v and v[fld] is not None:
                _ = float(v[fld])
        gs = v.get("geometry_source")
        if gs is not None and not isinstance(gs, Mapping):
            raise ValueError("geometry_source must be an object")


def write_spatial_sampling(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    validate_spatial_sampling(payload)
    p = out_dir / "spatial_sampling.json"
    write_json(p, payload)
    return p


def validate_stress_model(d: Mapping[str, Any]) -> None:
    """Lightweight validator for ``stress_model.json``."""
    if not isinstance(d, Mapping):
        raise ValueError("stress_model must be a JSON object")
    if str(d.get("schema_version", "")) != STRESS_MODEL_SCHEMA_VERSION:
        raise ValueError("stress_model.schema_version mismatch")
    tier = str(d.get("tier", ""))
    if tier not in ("A", "B"):
        raise ValueError("stress_model.tier must be 'A' or 'B'")
    if "proxy" not in d or not isinstance(d.get("proxy"), Mapping):
        raise ValueError("stress_model.proxy must be an object")
    ev = d.get("external_events", [])
    if ev is not None and not isinstance(ev, list):
        raise ValueError("stress_model.external_events must be a list")


def write_stress_model(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    validate_stress_model(payload)
    p = out_dir / "stress_model.json"
    write_json(p, payload)
    return p


def validate_neuromod_model(d: Mapping[str, Any]) -> None:
    """Lightweight validator for ``neuromod_model.json``."""
    if not isinstance(d, Mapping):
        raise ValueError("neuromod_model must be a JSON object")
    if str(d.get("schema_version", "")) != NEUROMOD_MODEL_SCHEMA_VERSION:
        raise ValueError("neuromod_model.schema_version mismatch")
    kin = d.get("kinetics")
    if not isinstance(kin, Mapping):
        raise ValueError("neuromod_model.kinetics must be an object")
    for k in ("tau_tonic_s", "tau_phasic_s"):
        if k not in kin:
            raise ValueError(f"neuromod_model.kinetics missing {k}")
        _ = float(kin.get(k))
    bounds = d.get("bounds")
    if bounds is not None:
        if not isinstance(bounds, Mapping):
            raise ValueError("neuromod_model.bounds must be an object")
        lo = float(bounds.get("min", 0.0))
        hi = float(bounds.get("max", 1.0))
        if not (lo < hi):
            raise ValueError("neuromod_model.bounds invalid")


def write_neuromod_model(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    validate_neuromod_model(payload)
    p = out_dir / "neuromod_model.json"
    write_json(p, payload)
    return p


def validate_neuromod_saturation_report(d: Mapping[str, Any]) -> None:
    if not isinstance(d, Mapping):
        raise ValueError("neuromod_saturation_report must be a JSON object")
    if str(d.get("schema_version", "")) != NEUROMOD_SATURATION_REPORT_SCHEMA_VERSION:
        raise ValueError("neuromod_saturation_report.schema_version mismatch")
    per = d.get("per_neuromod")
    if per is None or not isinstance(per, Mapping):
        raise ValueError("neuromod_saturation_report.per_neuromod must be an object")


def write_neuromod_saturation_report(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    validate_neuromod_saturation_report(payload)
    p = out_dir / "neuromod_saturation_report.json"
    write_json(p, payload)
    return p


def write_anxiety_index_model(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "anxiety_index_model.json"
    write_json(p, dict(payload))
    return p


def write_anxiety_index_uncertainty(out_dir: Path, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "anxiety_index_uncertainty.json"
    write_json(p, dict(payload))
    return p
