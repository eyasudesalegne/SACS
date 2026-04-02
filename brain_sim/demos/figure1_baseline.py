from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ._util import ensure_dir


def run(out_root: Path) -> dict:
    """Figure 1: Baseline time series for key signals."""
    from brain_sim.simulation import SimulationWithAnalytics

    sim = SimulationWithAnalytics(duration=20.0, dt=0.001, seed=0, neuron_scale=0.15, log_every_steps=500)
    sim.run(run_analytics=True)

    run_dir = sim.save_run(out_root / "fig1_baseline_run")

    t = sim.records.get("t")
    y = sim.records.get("anxiety_index")

    fig_out = ensure_dir(out_root / "figures")
    if t is not None and y is not None:
        plt.figure()
        plt.plot(np.asarray(t), np.asarray(y))
        plt.xlabel("Time (s)")
        plt.ylabel("Anxiety index (unitless proxy)")
        plt.title("Figure 1 — Baseline anxiety index")
        plt.tight_layout()
        plt.savefig(fig_out / "figure1_baseline.png", dpi=160)
        plt.close()

    return {"run_dir": str(run_dir), "figure": str(fig_out / "figure1_baseline.png")}
