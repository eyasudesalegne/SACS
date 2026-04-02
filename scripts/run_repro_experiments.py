"""One-click reproducible experiment suite.

Generates:
  1) Stability plots
  2) Neuromod trajectories
  3) Treatment response curves
  4) Core network metrics

Outputs are written into a single directory (JSON + PNG).

Requires plotting extras:
  pip install -e .[analytics]

Usage:
  python scripts/run_repro_experiments.py --out runs/experiments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Allow running from a source checkout without installing.
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from brain_sim.diagnostics import set_simulation_parameters
from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.treatments import apply_treatment


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Matplotlib is required for experiment plots. Install with: pip install -e .[analytics]"
        ) from e
    return plt


def _run_case(
    *,
    name: str,
    out_dir: Path,
    seed: int,
    severity_profile: dict,
    duration: float,
    dt: float,
    neuron_scale: float,
    treatment_name: str | None = None,
    treatment_dose: float = 1.0,
    treatment_frequency_hz: float = 0.0,
):
    sim = SimulationWithAnalytics(
        dt=dt,
        duration=duration,
        seed=seed,
        neuron_scale=neuron_scale,
        log_every_steps=0,
        record_weights_every_steps=50,
        homeo_every_steps=25,
    )

    severity = set_simulation_parameters(sim, severity_profile)
    if treatment_name:
        # Map our unitless sweep dose into apply_treatment's intensity*dosage.
        apply_treatment(
            sim,
            treatment_name=treatment_name,
            intensity=1.0,
            dosage=float(treatment_dose),
            frequency_hz=float(treatment_frequency_hz),
        )

    sim.run(run_analytics=False)

    # save core outputs
    case_dir = out_dir / name
    sim.save_run(case_dir)
    (case_dir / "severity.json").write_text(json.dumps({"severity": severity, **severity_profile}, indent=2), encoding="utf-8")

    # also dump a minimal metrics JSON for quick inspection
    rec = sim.records
    summary = {
        "anxiety_index_end": float(rec.get("anxiety_index", [0.0])[-1]) if rec.get("anxiety_index") else 0.0,
        "amy_rate_end": float(rec.get("amy_rate_hz", [0.0])[-1]) if rec.get("amy_rate_hz") else 0.0,
        "pfc_rate_end": float(rec.get("pfc_rate_hz", [0.0])[-1]) if rec.get("pfc_rate_hz") else 0.0,
        "bnst_rate_end": float(rec.get("bnst_rate_hz", [0.0])[-1]) if rec.get("bnst_rate_hz") else 0.0,
        "mean_weight_end": float(rec.get("mean_weight", [0.0])[-1]) if rec.get("mean_weight") else 0.0,
        "mean_abs_delta_weight_end": float(rec.get("mean_abs_delta_weight", [0.0])[-1]) if rec.get("mean_abs_delta_weight") else 0.0,
    }
    (case_dir / "case_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return sim


def _plot_case(sim: SimulationWithAnalytics, out_png: Path, title: str):
    plt = _import_matplotlib()
    rec = sim.records

    t = np.asarray(rec.get("t", []), dtype=float)
    anx = np.asarray(rec.get("anxiety_index", []), dtype=float)
    amy = np.asarray(rec.get("amy_rate_hz", []), dtype=float)
    pfc = np.asarray(rec.get("pfc_rate_hz", []), dtype=float)
    bnst = np.asarray(rec.get("bnst_rate_hz", []), dtype=float)
    w = np.asarray(rec.get("mean_weight", []), dtype=float)
    dw = np.asarray(rec.get("mean_abs_delta_weight", []), dtype=float)
    cort = np.asarray(rec.get("cort", []), dtype=float)
    ne = np.asarray(rec.get("ne", []), dtype=float)
    ht = np.asarray(rec.get("ht", []), dtype=float)

    fig = plt.figure(figsize=(12, 8))

    ax1 = fig.add_subplot(221)
    ax1.plot(t, anx)
    ax1.set_title("Anxiety index")
    ax1.set_xlabel("t (s)")
    ax1.set_ylabel("index")

    ax2 = fig.add_subplot(222)
    ax2.plot(t, amy, label="Amygdala")
    ax2.plot(t, pfc, label="PFC")
    ax2.plot(t, bnst, label="BNST")
    ax2.set_title("Circuit rates (Hz)")
    ax2.set_xlabel("t (s)")
    ax2.set_ylabel("Hz")
    ax2.legend()

    ax3 = fig.add_subplot(223)
    ax3.plot(t, w, label="mean w")
    ax3.plot(t, dw, label="mean |Δw|")
    ax3.set_title("Plasticity stability")
    ax3.set_xlabel("t (s)")
    ax3.legend()

    ax4 = fig.add_subplot(224)
    ax4.plot(t, cort, label="Cort")
    ax4.plot(t, ne, label="NE")
    ax4.plot(t, ht, label="5-HT")
    ax4.set_title("Neuromod trajectories")
    ax4.set_xlabel("t (s)")
    ax4.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="runs/experiments")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--neuron-scale", type=float, default=0.08)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Baseline (adult-like)
    baseline_profile = {
        "baseline_anxiety": 0.2,
        "stress_level": 0.2,
        "cortisol_sensitivity": 1.0,
        "sleep_deficit": 0.0,
        "cognitive_control": 0.7,
    }

    # High severity
    severe_profile = {
        "baseline_anxiety": 0.8,
        "stress_level": 0.85,
        "cortisol_sensitivity": 1.3,
        "sleep_deficit": 0.6,
        "cognitive_control": 0.25,
    }

    sims = {}
    sims["baseline"] = _run_case(
        name="baseline",
        out_dir=out_dir,
        seed=args.seed,
        severity_profile=baseline_profile,
        duration=args.duration,
        dt=args.dt,
        neuron_scale=args.neuron_scale,
    )

    sims["severe"] = _run_case(
        name="severe",
        out_dir=out_dir,
        seed=args.seed,
        severity_profile=severe_profile,
        duration=args.duration,
        dt=args.dt,
        neuron_scale=args.neuron_scale,
    )

    sims["severe_ssri"] = _run_case(
        name="severe_ssri",
        out_dir=out_dir,
        seed=args.seed,
        severity_profile=severe_profile,
        duration=args.duration,
        dt=args.dt,
        neuron_scale=args.neuron_scale,
        treatment_name="SSRI",
        treatment_dose=1.0,
    )
    sims["severe_benzo"] = _run_case(
        name="severe_benzo",
        out_dir=out_dir,
        seed=args.seed,
        severity_profile=severe_profile,
        duration=args.duration,
        dt=args.dt,
        neuron_scale=args.neuron_scale,
        treatment_name="Benzodiazepine",
        treatment_dose=0.7,
    )
    sims["severe_cbt"] = _run_case(
        name="severe_cbt",
        out_dir=out_dir,
        seed=args.seed,
        severity_profile=severe_profile,
        duration=args.duration,
        dt=args.dt,
        neuron_scale=args.neuron_scale,
        treatment_name="CBT",
        treatment_dose=0.8,
    )

    # Plots per case
    for name, sim in sims.items():
        _plot_case(sim, out_dir / f"{name}_summary.png", title=name)

    # Treatment response curve (dose sweep)
    plt = _import_matplotlib()
    doses = np.linspace(0.0, 1.0, 6)
    curve = []
    for d in doses:
        sim = _run_case(
            name=f"dose_sweep_ssri_{d:.2f}",
            out_dir=out_dir,
            seed=args.seed,
            severity_profile=severe_profile,
            duration=args.duration,
            dt=args.dt,
            neuron_scale=args.neuron_scale,
            treatment_name="SSRI",
            treatment_dose=float(d),
        )
        anx_end = float(sim.records.get("anxiety_index", [0.0])[-1]) if sim.records.get("anxiety_index") else 0.0
        curve.append((float(d), anx_end))

    (out_dir / "treatment_response_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    ax.plot([c[0] for c in curve], [c[1] for c in curve], marker="o")
    ax.set_xlabel("SSRI dose (0..1)")
    ax.set_ylabel("anxiety_index (end)")
    ax.set_title("Treatment response curve (demo)")
    fig.tight_layout()
    fig.savefig(out_dir / "treatment_response_curve.png", dpi=160)
    plt.close(fig)

    print(f"Wrote experiment artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
