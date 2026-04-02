from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ._util import ensure_dir


def run(out_root: Path) -> dict:
    """Figure 2: Severity sweep (schematic) and resulting mean anxiety index."""
    from brain_sim.simulation import SimulationWithAnalytics
    from brain_sim.treatments import apply_severity_to_sim

    severities = [0.0, 0.25, 0.5, 0.75, 1.0]
    means = []
    run_dirs = []

    for s in severities:
        sim = SimulationWithAnalytics(duration=15.0, dt=0.001, seed=0, neuron_scale=0.12, log_every_steps=500)
        apply_severity_to_sim(sim, float(s), "amygdala_bias")
        sim.run(run_analytics=True)
        run_dir = sim.save_run(out_root / f"fig2_sev_{s:.2f}")
        run_dirs.append(str(run_dir))
        y = sim.records.get("anxiety_index")
        means.append(float(np.mean(y)) if y is not None else float("nan"))

    fig_out = ensure_dir(out_root / "figures")
    plt.figure()
    plt.plot(severities, means, marker="o")
    plt.xlabel("Severity (0–1)")
    plt.ylabel("Mean anxiety index")
    plt.title("Figure 2 — Severity sweep")
    plt.tight_layout()
    plt.savefig(fig_out / "figure2_severity_sweep.png", dpi=160)
    plt.close()

    return {"run_dirs": run_dirs, "figure": str(fig_out / "figure2_severity_sweep.png")}
