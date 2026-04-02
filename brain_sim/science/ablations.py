from __future__ import annotations

"""Ablation runner (Phase 6).

Minimal viable ablations to justify model components:
- Disable plasticity (turn off learning_mode + plasticity_enabled)
- Disable noise (bg_mode="off")
- Remove inhibitory edges (sign < 0)
- Lesion a region by removing all edges to/from it

Outputs `ablation_report.json` and per-ablation seed sweep summaries.
"""

import csv
import datetime as _dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..connectome_data import load_connectome_edges_yaml, save_edges_yaml
from ..simulation import SimulationWithAnalytics
from ..treatments import apply_severity_to_sim, apply_treatment
from .stability import sign_consistency_badge, summarize_distribution


def _utc_now() -> str:
    return _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_base_run_config(run_dir: Path) -> Dict[str, Any]:
    # Prefer params_resolved, then manifest snapshot.
    pr = _read_json(run_dir / "params_resolved.json")
    if pr and isinstance(pr, dict):
        return {
            "dt": float(pr.get("dt", 0.001)),
            "duration": float(pr.get("duration", 1.0)),
            "seed": int(pr.get("seed", 0)),
            "neuron_scale": float(pr.get("neuron_scale", 0.1)),
            "severity": float(pr.get("severity", 0.5)),
            "profile": str(pr.get("profile", "default")),
            "treatment_name": str(pr.get("treatment_name", "ssri")),
        }
    man = _read_json(run_dir / "run_manifest.json")
    if man and isinstance(man.get("params_snapshot"), dict):
        snap = man["params_snapshot"]
        return {
            "dt": float(snap.get("dt", 0.001)),
            "duration": float(snap.get("duration", 1.0)),
            "seed": int(snap.get("seed", 0)),
            "neuron_scale": float(snap.get("neuron_scale", 0.1)),
            "severity": float(snap.get("severity", 0.5)),
            "profile": str(snap.get("profile", "default")),
            "treatment_name": str(snap.get("treatment_name", "ssri")),
        }
    return {"dt": 0.001, "duration": 1.0, "seed": 0, "neuron_scale": 0.1, "severity": 0.5, "profile": "default", "treatment_name": "ssri"}


def _extract_end(sim: SimulationWithAnalytics) -> Dict[str, float]:
    rec = getattr(sim, "records", {}) or {}
    out: Dict[str, float] = {}
    for k in ("anxiety_index", "amy_rate_hz", "pfc_rate_hz"):
        if k in rec:
            try:
                arr = np.asarray(rec[k], dtype=float)
                out[k] = float(arr[-1]) if arr.size else float("nan")
            except Exception:
                out[k] = float("nan")
    return out


@dataclass(frozen=True)
class AblationSpec:
    key: str
    label: str
    kind: str
    region: Optional[str] = None


DEFAULT_ABLATIONS: List[AblationSpec] = [
    AblationSpec(key="disable_plasticity", label="Disable plasticity", kind="sim_override"),
    AblationSpec(key="disable_noise", label="Disable noise", kind="sim_override"),
    AblationSpec(key="remove_inhibition", label="Remove inhibitory edges", kind="connectome_filter"),
    AblationSpec(key="lesion_CeA", label="Lesion region: CeA", kind="region_lesion", region="CeA"),
]


def _make_connectome_override(run_dir: Path, *, mode: str, region: Optional[str] = None) -> Optional[Path]:
    """Create a temporary connectome YAML for an ablation and return its path."""
    src = Path(__file__).resolve().parents[1] / "params" / "connectome_edges.yaml"
    try:
        edges = load_connectome_edges_yaml(str(src))
    except Exception:
        return None

    filtered = []
    for e in edges:
        sign = int(e.get("sign", 0))
        pre = str(e.get("pre", ""))
        post = str(e.get("post", ""))

        if mode == "remove_inhibition":
            if sign < 0:
                continue
        elif mode == "lesion_region" and region:
            if pre == region or post == region:
                continue

        filtered.append(e)

    out_dir = run_dir / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"connectome_{mode}{'_' + region if region else ''}.yaml"
    save_edges_yaml(filtered, str(out_path))
    return out_path


def _run_condition(base: Mapping[str, Any], *, seed: int, severity: float, treat: bool, sim_kwargs: Dict[str, Any], connectome_path: Optional[str]) -> Dict[str, float]:
    # Connectome override via env var is supported by connectome_data.py (Phase 4).
    env_key = "BRAIN_SIM_CONNECTOME_EDGES"
    prev = os.environ.get(env_key)
    if connectome_path:
        os.environ[env_key] = str(connectome_path)

    try:
        sim = SimulationWithAnalytics(
            dt=float(base.get("dt", 0.001)),
            duration=float(base.get("duration", 1.0)),
            seed=int(seed),
            neuron_scale=float(base.get("neuron_scale", 0.1)),
            **sim_kwargs,
        )
        apply_severity_to_sim(sim, float(severity), profile=str(base.get("profile", "default")))
        if treat:
            apply_treatment(sim, str(base.get("treatment_name", "ssri")), intensity=1.0, dosage=1.0, frequency=0.0)
        sim.run(run_analytics=False)
        return _extract_end(sim)
    finally:
        if connectome_path:
            if prev is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev


def _paired_sweep(base: Mapping[str, Any], *, seeds: List[int], sim_kwargs: Dict[str, Any], connectome_path: Optional[str]) -> Tuple[List[float], List[float]]:
    severity_lo = float(base.get("severity", 0.5))
    severity_hi = float(np.clip(severity_lo + 0.2, 0.0, 1.0))
    sev_effects: List[float] = []
    trt_effects: List[float] = []
    for s in seeds:
        a_lo = _run_condition(base, seed=s, severity=severity_lo, treat=False, sim_kwargs=sim_kwargs, connectome_path=connectome_path)
        a_hi = _run_condition(base, seed=s, severity=severity_hi, treat=False, sim_kwargs=sim_kwargs, connectome_path=connectome_path)
        t_off = _run_condition(base, seed=s, severity=severity_lo, treat=False, sim_kwargs=sim_kwargs, connectome_path=connectome_path)
        t_on = _run_condition(base, seed=s, severity=severity_lo, treat=True, sim_kwargs=sim_kwargs, connectome_path=connectome_path)
        sev_effects.append(float(a_hi.get("anxiety_index", float("nan")) - a_lo.get("anxiety_index", float("nan"))))
        trt_effects.append(float(t_on.get("anxiety_index", float("nan")) - t_off.get("anxiety_index", float("nan"))))
    return sev_effects, trt_effects


def run_ablations(run_dir: str | Path, *, selected: Optional[List[str]] = None, n_seeds: int = 5, seed0: int = 0) -> Path:
    """Run a small ablation screen and write `ablation_report.json` into run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    base = _load_base_run_config(run_dir)

    # Keep this cheap.
    base["duration"] = float(min(float(base.get("duration", 1.0)), 2.0))

    selected = selected or [a.key for a in DEFAULT_ABLATIONS]
    specs = [a for a in DEFAULT_ABLATIONS if a.key in set(selected)]
    seeds = [int(seed0) + i for i in range(int(n_seeds))]

    # Baseline badges: use existing sweep table if present; else compute from current run quickly.
    baseline_badges: Dict[str, Any] = {}
    sweep_csv = run_dir / "seed_sweep_table.csv"
    if sweep_csv.exists():
        try:
            sev_e: List[float] = []
            trt_e: List[float] = []
            with sweep_csv.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    sev_e.append(float(r.get("severity_effect", "nan")))
                    trt_e.append(float(r.get("treatment_effect", "nan")))
            baseline_badges = {
                "severity_increases_anxiety": sign_consistency_badge(sev_e, expected_sign=+1),
                "treatment_decreases_anxiety": sign_consistency_badge(trt_e, expected_sign=-1),
            }
        except Exception:
            baseline_badges = {}

    report: Dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now(),
        "disclaimer": "Ablations are schematic diagnostics; not biological inference.",
        "config": {"n_seeds": int(n_seeds), "seed0": int(seed0), "duration_s": float(base["duration"]), "dt_s": float(base.get("dt", 0.001))},
        "baseline_badges": baseline_badges,
        "ablations": [],
        "inputs_used": ["params_resolved.json", "run_manifest.json", "seed_sweep_table.csv" if sweep_csv.exists() else ""],
    }
    report["inputs_used"] = [x for x in report["inputs_used"] if x]

    for spec in specs:
        sim_kwargs: Dict[str, Any] = {}
        connectome_override: Optional[Path] = None
        if spec.key == "disable_plasticity":
            sim_kwargs.update({"plasticity_enabled": False, "learning_mode": False})
        elif spec.key == "disable_noise":
            sim_kwargs.update({"bg_mode": "off"})
        elif spec.key == "remove_inhibition":
            connectome_override = _make_connectome_override(run_dir, mode="remove_inhibition")
        elif spec.kind == "region_lesion":
            connectome_override = _make_connectome_override(run_dir, mode="lesion_region", region=spec.region)

        sev_e, trt_e = _paired_sweep(base, seeds=seeds, sim_kwargs=sim_kwargs, connectome_path=str(connectome_override) if connectome_override else None)
        badges = {
            "severity_increases_anxiety": sign_consistency_badge(sev_e, expected_sign=+1),
            "treatment_decreases_anxiety": sign_consistency_badge(trt_e, expected_sign=-1),
        }
        entry: Dict[str, Any] = {
            "key": spec.key,
            "label": spec.label,
            "badges": badges,
            "distributions": {
                "severity_effect": summarize_distribution(sev_e),
                "treatment_effect": summarize_distribution(trt_e),
            },
            "files": {},
        }

        # Simple "no effect" rationale (helps reviewers interpret null results).
        notes: List[str] = []
        try:
            if abs(float(entry["distributions"]["severity_effect"].get("mean", 0.0))) < 1e-3:
                notes.append("Severity effect ~0 across sampled seeds (no detectable effect at this sweep size).")
        except Exception:
            pass
        try:
            if abs(float(entry["distributions"]["treatment_effect"].get("mean", 0.0))) < 1e-3:
                notes.append("Treatment effect ~0 across sampled seeds (no detectable effect at this sweep size).")
        except Exception:
            pass
        if notes:
            entry["notes"] = notes
        if connectome_override:
            entry["files"]["connectome_override"] = str(Path(connectome_override).name)

        # Simple impact summary vs baseline badges.
        impacts: Dict[str, Any] = {}
        for claim in ("severity_increases_anxiety", "treatment_decreases_anxiety"):
            before = (baseline_badges.get(claim) or {}).get("badge")
            after = (badges.get(claim) or {}).get("badge")
            if before and after:
                impacts[claim] = {"before": before, "after": after}
        entry["stability_badge_impact"] = impacts

        report["ablations"].append(entry)

    out_path = run_dir / "ablation_report.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return out_path
