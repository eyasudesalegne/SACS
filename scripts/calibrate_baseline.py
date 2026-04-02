"""Deterministic baseline calibrator.

This script is intentionally simple (grid search) so results are reproducible.
It optimizes a small set of baseline parameters to hit broad target firing bands
and stability constraints.

Requires plotting extras for PNG outputs:
  pip install -e .[analytics]

Usage:
  python scripts/calibrate_baseline.py --out runs/calibration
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


def _try_import_matplotlib():
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return None
    return plt


def _evaluate(sim: SimulationWithAnalytics) -> dict:
    # summarize final window
    rec = sim.records
    # use last 50% of recorded points
    n = len(rec.get("anxiety_index", []))
    lo = n // 2 if n > 0 else 0

    def mean_of(key: str) -> float:
        v = np.asarray(rec.get(key, []), dtype=float)
        return float(np.nanmean(v[lo:])) if v.size else 0.0

    out = {
        "amy_rate_hz": mean_of("amy_rate_hz"),
        "pfc_rate_hz": mean_of("pfc_rate_hz"),
        "bnst_rate_hz": mean_of("bnst_rate_hz"),
        "cort": mean_of("cort"),
        "ne": mean_of("ne"),
        "ht": mean_of("ht"),
        "mean_weight": mean_of("mean_weight"),
        "mean_abs_delta_weight": mean_of("mean_abs_delta_weight"),
        "anxiety_index": mean_of("anxiety_index"),
    }
    return out


def _objective(m: dict) -> float:
    # Broad target bands: encourage being near the midpoints.
    targets = {
        "amy_rate_hz": 3.0,
        "pfc_rate_hz": 5.0,
        "bnst_rate_hz": 2.0,
        "cort": 0.2,
        "ne": 0.2,
        "ht": 0.2,
    }
    weights = {
        "amy_rate_hz": 1.0,
        "pfc_rate_hz": 1.0,
        "bnst_rate_hz": 1.0,
        "cort": 0.4,
        "ne": 0.4,
        "ht": 0.4,
    }

    err = 0.0
    for k, t in targets.items():
        err += float(weights[k]) * float((m[k] - t) ** 2)

    # Stability penalties
    if m["mean_abs_delta_weight"] > 0.25:
        err += 10.0 * float((m["mean_abs_delta_weight"] - 0.25) ** 2)
    if not (0.0 <= m["anxiety_index"] <= 1.0):
        err += 10.0
    return float(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="runs/calibration")
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--neuron-scale", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Small grid: fast + deterministic
    bias_exc_grid = [6.0, 7.0, 8.0, 9.0, 10.0]
    bias_inh_grid = [3.0, 3.5, 4.0, 4.5, 5.0]

    results = []
    best = None
    best_obj = 1e18

    for be in bias_exc_grid:
        for bi in bias_inh_grid:
            sim = SimulationWithAnalytics(
                dt=args.dt,
                duration=args.duration,
                seed=args.seed,
                neuron_scale=args.neuron_scale,
                baseline_bias_exc=be,
                baseline_bias_inh=bi,
                plasticity_enabled=True,
                log_every_steps=0,
                record_weights_every_steps=50,
                homeo_every_steps=25,
            )

            # low-severity baseline profile
            patient_inputs = {
                "baseline_anxiety": 0.2,
                "stress_level": 0.2,
                "cortisol_sensitivity": 1.0,
                "sleep_deficit": 0.0,
                "cognitive_control": 0.7,
            }
            set_simulation_parameters(sim, patient_inputs)

            sim.run(run_analytics=False)
            m = _evaluate(sim)
            obj = _objective(m)

            row = {"baseline_bias_exc": be, "baseline_bias_inh": bi, "objective": obj, **m}
            results.append(row)
            if obj < best_obj:
                best_obj = obj
                best = row

    (out_dir / "calibration_grid.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "calibration_best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")

    # Generalization: run best across multiple seeds
    gen = []
    for seed in [0, 1, 2, 3, 4]:
        sim = SimulationWithAnalytics(
            dt=args.dt,
            duration=args.duration,
            seed=seed,
            neuron_scale=args.neuron_scale,
            baseline_bias_exc=float(best["baseline_bias_exc"]),
            baseline_bias_inh=float(best["baseline_bias_inh"]),
            plasticity_enabled=True,
            log_every_steps=0,
            record_weights_every_steps=50,
            homeo_every_steps=25,
        )
        patient_inputs = {
            "baseline_anxiety": 0.2,
            "stress_level": 0.2,
            "cortisol_sensitivity": 1.0,
            "sleep_deficit": 0.0,
            "cognitive_control": 0.7,
        }
        set_simulation_parameters(sim, patient_inputs)
        sim.run(run_analytics=False)
        m = _evaluate(sim)
        gen.append({"seed": seed, **m})

    (out_dir / "calibration_generalization.json").write_text(json.dumps(gen, indent=2), encoding="utf-8")

    # Optional plots
    plt = _try_import_matplotlib()
    if plt is not None:
        # heatmap-like grid plot of objective
        be_vals = np.array(sorted(set(r["baseline_bias_exc"] for r in results)), dtype=float)
        bi_vals = np.array(sorted(set(r["baseline_bias_inh"] for r in results)), dtype=float)
        Z = np.full((bi_vals.size, be_vals.size), np.nan)
        for r in results:
            i = int(np.where(bi_vals == r["baseline_bias_inh"])[0][0])
            j = int(np.where(be_vals == r["baseline_bias_exc"])[0][0])
            Z[i, j] = r["objective"]
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(111)
        im = ax.imshow(Z, aspect="auto", origin="lower")
        ax.set_xticks(range(be_vals.size))
        ax.set_xticklabels([f"{v:.1f}" for v in be_vals])
        ax.set_yticks(range(bi_vals.size))
        ax.set_yticklabels([f"{v:.1f}" for v in bi_vals])
        ax.set_xlabel("baseline_bias_exc")
        ax.set_ylabel("baseline_bias_inh")
        ax.set_title("Calibration objective (lower is better)")
        fig.colorbar(im, ax=ax, label="objective")
        fig.tight_layout()
        fig.savefig(out_dir / "calibration_objective_grid.png", dpi=160)

        # generalization plot
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(111)
        ax.plot([g["seed"] for g in gen], [g["anxiety_index"] for g in gen], marker="o")
        ax.set_xlabel("seed")
        ax.set_ylabel("anxiety_index")
        ax.set_title("Generalization check: anxiety_index across seeds")
        fig.tight_layout()
        fig.savefig(out_dir / "calibration_generalization.png", dpi=160)

    print(f"Wrote calibration artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
