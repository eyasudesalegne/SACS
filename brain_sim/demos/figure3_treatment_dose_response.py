from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ._util import ensure_dir


def run(out_root: Path) -> dict:
    """Figure 3: Dose response for one treatment (schematic)."""
    from brain_sim.simulation import SimulationWithAnalytics
    from brain_sim.treatments import apply_severity_to_sim, apply_treatment

    doses = [0.0, 0.25, 0.5, 0.75, 1.0]
    means = []
    run_dirs = []

    for d in doses:
        sim = SimulationWithAnalytics(duration=15.0, dt=0.001, seed=0, neuron_scale=0.12, log_every_steps=500)
        apply_severity_to_sim(sim, 0.7, "amygdala_bias")
        if d > 0:
            apply_treatment(sim, "SSRI", intensity=0.6, dosage=float(d), frequency=1.0)
        sim.run(run_analytics=True)
        run_dir = sim.save_run(out_root / f"fig3_dose_{d:.2f}")
        run_dirs.append(str(run_dir))
        y = sim.records.get("anxiety_index")
        means.append(float(np.mean(y)) if y is not None else float("nan"))

    fig_out = ensure_dir(out_root / "figures")
    plt.figure()
    plt.plot(doses, means, marker="o")
    plt.xlabel("Dose (normalized)")
    plt.ylabel("Mean anxiety index")
    plt.title("Figure 3 — Treatment dose response (schematic)")
    plt.tight_layout()
    plt.savefig(fig_out / "figure3_treatment_dose_response.png", dpi=160)
    plt.close()

    return {"run_dirs": run_dirs, "figure": str(fig_out / "figure3_treatment_dose_response.png")}
