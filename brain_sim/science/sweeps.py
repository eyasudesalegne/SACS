from __future__ import annotations

"""Seed sweeps for robustness (Phase 3).

Minimal viable implementation:
- Runs N seeds for two paired conditions (A vs B)
  * Severity claim: severity_hi > severity_lo should increase anxiety_index.
  * Treatment claim: treatment_on should decrease anxiety_index vs off (schematic).
- Stores distributions and a PASS/WARN/FAIL badge based on sign consistency.

Designed to be cheap and deterministic.
"""

import csv
import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..simulation import SimulationWithAnalytics
from ..treatments import apply_severity_to_sim, apply_treatment
from ..connectome_data import load_connectome_edges_yaml, _typed_edges_from_yaml
from .stability import sign_consistency_badge, summarize_distribution
from .targets import build_calibration_targets_from_run
from .sensitivity import screen_edges_tornado, save_sensitivity_report


@dataclass(frozen=True)
class SweepConfig:
    n_seeds: int = 20
    seed0: int = 0
    severity_delta: float = 0.2
    treatment_name: str = "ssri"
    treatment_intensity: float = 1.0
    duration_s: Optional[float] = None
    dt_s: Optional[float] = None
    neuron_scale: Optional[float] = None
    profile: str = "default"
    backend: str = "sim"  # "sim" or "synthetic" (tests)


def _utc_now() -> str:
    return _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_base_run_config(run_dir: Path) -> Dict[str, Any]:
    run_summary = _read_json(run_dir / "run_summary.json")
    if run_summary and isinstance(run_summary.get("run"), dict):
        return {
            "dt": float(run_summary["run"].get("dt", 0.001)),
            "duration": float(run_summary["run"].get("duration", 1.0)),
            "seed": int(run_summary["run"].get("seed", 0)),
            "neuron_scale": float(run_summary["run"].get("neuron_scale", 0.1)),
            "severity": float(run_summary.get("severity", 0.5)),
            "profile": "default",
            "treatment_name": str(((run_summary.get("treatment") or {}).get("name", "ssri"))),
        }

    params_resolved = _read_json(run_dir / "params_resolved.json")
    if params_resolved and isinstance(params_resolved, dict):
        return {
            "dt": float(params_resolved.get("dt", 0.001)),
            "duration": float(params_resolved.get("duration", 1.0)),
            "seed": int(params_resolved.get("seed", 0)),
            "neuron_scale": float(params_resolved.get("neuron_scale", 0.1)),
            "severity": float(params_resolved.get("severity", 0.5)),
            "profile": str(params_resolved.get("profile", "default")),
            "treatment_name": str(params_resolved.get("treatment_name", "ssri")),
        }

    manifest = _read_json(run_dir / "run_manifest.json")
    if manifest and isinstance(manifest.get("params_snapshot"), dict):
        snap = manifest["params_snapshot"]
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


def _extract_end_metrics(sim: SimulationWithAnalytics) -> Dict[str, float]:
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


def _run_condition_sim(base: Mapping[str, Any], *, seed: int, severity: float, treat: bool, cfg: SweepConfig) -> Dict[str, float]:
    sim = SimulationWithAnalytics(
        dt=float(cfg.dt_s if cfg.dt_s is not None else base.get("dt", 0.001)),
        duration=float(cfg.duration_s if cfg.duration_s is not None else base.get("duration", 1.0)),
        seed=int(seed),
        neuron_scale=float(cfg.neuron_scale if cfg.neuron_scale is not None else base.get("neuron_scale", 0.1)),
    )
    apply_severity_to_sim(sim, float(severity), profile=str(cfg.profile or base.get("profile", "default")))
    if treat:
        apply_treatment(sim, str(cfg.treatment_name), intensity=float(cfg.treatment_intensity), dosage=1.0, frequency=0.0)
    sim.run(run_analytics=False)
    return _extract_end_metrics(sim)


def _run_condition_synth(rng: np.random.Generator, *, severity: float, treat: bool) -> Dict[str, float]:
    noise = float(rng.normal(0.0, 0.03))
    anxiety = float(np.clip(0.25 + 0.8 * float(severity) - (0.08 if treat else 0.0) + noise, 0.0, 1.0))
    rate = float(20.0 + 10.0 * float(severity) + float(rng.normal(0.0, 1.0)))
    return {"anxiety_index": anxiety, "amy_rate_hz": rate, "pfc_rate_hz": float(rate - 0.4)}


def run_seed_sweep(run_dir: str | Path, *, cfg: Optional[SweepConfig] = None) -> Tuple[Path, Path, Optional[Path]]:
    cfg = cfg or SweepConfig()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    base = _load_base_run_config(run_dir)
    severity_lo = float(base.get("severity", 0.5))
    severity_hi = float(np.clip(severity_lo + float(cfg.severity_delta), 0.0, 1.0))
    tname = str(base.get("treatment_name", cfg.treatment_name) or cfg.treatment_name)
    cfg = SweepConfig(
        n_seeds=int(cfg.n_seeds),
        seed0=int(cfg.seed0),
        severity_delta=float(cfg.severity_delta),
        treatment_name=tname,
        treatment_intensity=float(cfg.treatment_intensity),
        duration_s=cfg.duration_s,
        dt_s=cfg.dt_s,
        neuron_scale=cfg.neuron_scale,
        profile=str(cfg.profile),
        backend=str(cfg.backend),
    )

    seeds = [int(cfg.seed0) + i for i in range(int(cfg.n_seeds))]
    rows: List[Dict[str, Any]] = []
    for s in seeds:
        if cfg.backend == "synthetic":
            rng = np.random.default_rng(int(s))
            a_lo = _run_condition_synth(rng, severity=severity_lo, treat=False)
            a_hi = _run_condition_synth(rng, severity=severity_hi, treat=False)
            t_off = _run_condition_synth(rng, severity=severity_lo, treat=False)
            t_on = _run_condition_synth(rng, severity=severity_lo, treat=True)
        else:
            a_lo = _run_condition_sim(base, seed=s, severity=severity_lo, treat=False, cfg=cfg)
            a_hi = _run_condition_sim(base, seed=s, severity=severity_hi, treat=False, cfg=cfg)
            t_off = _run_condition_sim(base, seed=s, severity=severity_lo, treat=False, cfg=cfg)
            t_on = _run_condition_sim(base, seed=s, severity=severity_lo, treat=True, cfg=cfg)

        rows.append(
            {
                "seed": int(s),
                "severity_lo": float(severity_lo),
                "severity_hi": float(severity_hi),
                "anxiety_lo": float(a_lo.get("anxiety_index", float("nan"))),
                "anxiety_hi": float(a_hi.get("anxiety_index", float("nan"))),
                "severity_effect": float(a_hi.get("anxiety_index", float("nan")) - a_lo.get("anxiety_index", float("nan"))),
                "treatment": str(cfg.treatment_name),
                "anxiety_treat_off": float(t_off.get("anxiety_index", float("nan"))),
                "anxiety_treat_on": float(t_on.get("anxiety_index", float("nan"))),
                "treatment_effect": float(t_on.get("anxiety_index", float("nan")) - t_off.get("anxiety_index", float("nan"))),
                "amy_rate_hz": float(a_lo.get("amy_rate_hz", float("nan"))),
                "pfc_rate_hz": float(a_lo.get("pfc_rate_hz", float("nan"))),
            }
        )

    severity_effects = [float(r["severity_effect"]) for r in rows]
    treatment_effects = [float(r["treatment_effect"]) for r in rows]
    anxiety_base = [float(r["anxiety_lo"]) for r in rows]

    badges = {
        "severity_increases_anxiety": sign_consistency_badge(severity_effects, expected_sign=+1),
        "treatment_decreases_anxiety": sign_consistency_badge(treatment_effects, expected_sign=-1),
    }

    report: Dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now(),
        "method": "paired_seed_sweep",
        "config": {
            "n_seeds": int(cfg.n_seeds),
            "seed0": int(cfg.seed0),
            "severity_lo": float(severity_lo),
            "severity_hi": float(severity_hi),
            "treatment_name": str(cfg.treatment_name),
            "treatment_intensity": float(cfg.treatment_intensity),
            "backend": str(cfg.backend),
        },
        "disclaimer": "Robustness screening only; not a guarantee of biological validity.",
        "distributions": {
            "anxiety_index_base": summarize_distribution(anxiety_base),
            "severity_effect": summarize_distribution(severity_effects),
            "treatment_effect": summarize_distribution(treatment_effects),
        },
        "badges": badges,
        "files": {
            "seed_sweep_table": "seed_sweep_table.csv",
            "seed_sweep_report": "seed_sweep_report.json",
        },
        "notes": [
            "Severity effect computed as anxiety_hi - anxiety_lo.",
            "Treatment effect computed as anxiety_treat_on - anxiety_treat_off.",
            "Badge is based on sign consistency across seeds.",
        ],
    }

    table_path = run_dir / "seed_sweep_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    report_path = run_dir / "seed_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")

    # Quick-look histograms for GUI.
    try:
        def _hist(vals: Sequence[float], title: str, fname: str) -> None:
            fig = plt.figure(figsize=(6, 3.2), dpi=140)
            ax = fig.add_subplot(1, 1, 1)
            vv = [float(v) for v in vals if v == v]
            ax.hist(vv, bins=16)
            ax.set_title(title)
            ax.set_ylabel("count")
            fig.tight_layout()
            fig.savefig(str(run_dir / fname))
            plt.close(fig)

        _hist(anxiety_base, "Anxiety index (base)", "seed_sweep_hist_anxiety_base.png")
        _hist(severity_effects, "Severity effect (hi - lo)", "seed_sweep_hist_severity_effect.png")
        _hist(treatment_effects, "Treatment effect (on - off)", "seed_sweep_hist_treatment_effect.png")
        report["files"].update(
            {
                "hist_anxiety_base": "seed_sweep_hist_anxiety_base.png",
                "hist_severity_effect": "seed_sweep_hist_severity_effect.png",
                "hist_treatment_effect": "seed_sweep_hist_treatment_effect.png",
            }
        )
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    except Exception:
        pass

    # Sensitivity: generate a cheap report if targets exist (or default targets).
    sens_path: Optional[Path] = None
    try:
        targets = _read_json(run_dir / "calibration_targets.json")
        if targets is None:
            targets = build_calibration_targets_from_run(run_dir)

        conn = load_connectome_edges_yaml(None)
        typed, _prov = _typed_edges_from_yaml(conn)
        edge_keys = [(e.pre_region, e.post_region) for e in typed]

        # Deterministic scalar objective: compare mean scale proxy to target.
        tval = 0.45
        for t in (targets.get("targets", []) or []):
            if str(t.get("id", "")) == "target_mean_anxiety_proxy":
                try:
                    tval = float(t.get("value"))
                except Exception:
                    tval = 0.45

        def _objective(scales: Mapping[Tuple[str, str], float]) -> float:
            mean_s = float(sum(float(v) for v in scales.values()) / max(1, len(scales)))
            pred = float(1.0 / (1.0 + np.exp(-0.2 * (mean_s - 1.0))))
            return float((pred - tval) ** 2)

        _rows, sens_report = screen_edges_tornado(edge_keys, _objective)
        sens_path = save_sensitivity_report(run_dir / "sensitivity_report.json", sens_report)
        report["files"]["sensitivity_report"] = "sensitivity_report.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    except Exception:
        sens_path = None

    return report_path, table_path, sens_path
