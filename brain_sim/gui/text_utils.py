"""Small UI-facing text helpers.

These helpers keep user-facing labels clean while allowing internal keys and
artifact filenames to remain available via tooltips or details panes.
"""

from __future__ import annotations

from pathlib import Path


_ACRONYMS = {
    "3d": "3D",
    "toml": "TOML",
    "json": "JSON",
    "npz": "NPZ",
    "hz": "Hz",
    "isi": "ISI",
    "cv": "CV",
    "pfc": "PFC",
    "mpfc": "mPFC",
    "vmpfc": "vmPFC",
    "dacc": "dACC",
    "dlpfc": "DLPFC",
    "ofc": "OFC",
    "cea": "CeA",
    "bla": "BLA",
    "la": "LA",
    "vlpag": "vlPAG",
    "vm": "vm",
    "ipac": "IPAC",
    "amyg": "AMYG",
    "bnst": "BNST",
    "pbnst": "pBNST",
    "qbnst": "qBNST",
    "ca1": "CA1",
    "ca3": "CA3",
    "dg": "DG",
}


def humanize_key(key: str) -> str:
    """Convert an internal key like `simple_firing_rates` into a clean label."""
    s = str(key).strip().replace("-", "_")
    parts = [p for p in s.split("_") if p]
    out = []
    for p in parts:
        low = p.lower()
        if low in _ACRONYMS:
            out.append(_ACRONYMS[low])
        else:
            out.append(p.capitalize())
    return " ".join(out) if out else str(key)


_ARTIFACT_TITLES = {
    "connectome_provenance.json": "Connectome provenance",
    "plasticity_model.json": "Plasticity model",
    "functional_connectivity.json": "Functional connectivity",
    "fc_meta.json": "Confounds metadata",
    "validation_report.json": "Validation report",
    "calibration_targets.json": "Calibration targets",
    "weight_fit_report.json": "Fit report",
    "sensitivity_report.json": "Sensitivity report",
    "seed_sweep_report.json": "Seed sweep report",
    "baseline_comparison.json": "Baseline comparison",
    "ablation_report.json": "Ablation report",
    "group_analytics.json": "Group analytics",
    "env.json": "Environment snapshot",
    "config.json": "Run configuration",
    "records.npz": "Recorded signals",
    "metrics.npz": "Metrics",
    "science_meta.json": "Science metadata",
}


def artifact_title(filename_or_path: str) -> str:
    """Friendly title for a run artifact.

    Accepts a filename or a full path. Falls back to a humanized stem.
    """
    name = Path(str(filename_or_path)).name
    if name in _ARTIFACT_TITLES:
        return _ARTIFACT_TITLES[name]
    stem = Path(name).stem
    return humanize_key(stem)


def artifact_details(filename_or_path: str) -> str:
    """Short, consistent details label for a run artifact file."""
    name = Path(str(filename_or_path)).name
    return f"Artifact file: {name}"
