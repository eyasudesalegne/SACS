#!/usr/bin/env python3
"""Validate Set 9 neuromod projection-based release/uptake model (<2s).

Runs a tiny deterministic scenario showing:
- Source activity pulse increases DA concentration
- Uptake controls decay speed
- Receptor density scaling changes effective signal
"""

import os
import sys
import numpy as np

# Allow running as `python scripts/validate_neuromod_projection_model.py` from repo root.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from brain_sim.neuromodulator import Neuromodulator  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)

    nm = Neuromodulator(
        dt=0.05,
        duration=1.0,
        rng=rng,
        noise_std=0.0,
        sources={"DA": "VTA", "NE": "LC", "5-HT": "DRN"},
        release_gain={"DA": 0.5, "NE": 0.0, "5-HT": 0.0},
        uptake_rates={"DA": 0.1, "NE": 0.1, "5-HT": 0.1},
        receptor_densities={"default": {"*": 1.0, "D1": 2.0}},
    )

    ext = {k: np.zeros(nm.N, dtype=float) for k in nm.concentrations.keys() if k != "Cort"}

    # Pulse source activity
    nm.step_dt(ext, stress_input=0.0, dt=0.5, source_activity={"VTA": 0.0})
    da0 = float(np.mean(nm.concentrations["DA"]))
    nm.step_dt(ext, stress_input=0.0, dt=0.5, source_activity={"VTA": 1.0})
    da1 = float(np.mean(nm.concentrations["DA"]))
    print(f"DA baseline={da0:.4f} after VTA pulse={da1:.4f} delta={da1-da0:+.4f}")
    print(f"Source activity (VTA)=1.0, release_gain(DA)=0.5, uptake=0.1")

    # Uptake decay comparison
    nm_low = Neuromodulator(dt=0.1, duration=1.0, rng=np.random.default_rng(1), noise_std=0.0, uptake_rates={"DA": 0.1, "NE": 0.1, "5-HT": 0.1})
    nm_high = Neuromodulator(dt=0.1, duration=1.0, rng=np.random.default_rng(1), noise_std=0.0, uptake_rates={"DA": 1.0, "NE": 0.1, "5-HT": 0.1})
    nm_low.concentrations["DA"][:] = 1.0
    nm_high.concentrations["DA"][:] = 1.0
    ext2 = {k: np.zeros(1, dtype=float) for k in nm_low.concentrations.keys() if k != "Cort"}
    nm_low.step_dt(ext2, stress_input=0.0, dt=1.0, source_activity={"VTA": 0.0})
    nm_high.step_dt(ext2, stress_input=0.0, dt=1.0, source_activity={"VTA": 0.0})
    print(f"Uptake decay: DA(t=1s) low_uptake=0.1 -> {nm_low.concentrations['DA'][0]:.4f}; high_uptake=1.0 -> {nm_high.concentrations['DA'][0]:.4f}")

    # Receptor density scaling examples
    eff_star = float(nm.get_effective_signal("DA", "*")[0])
    eff_d1 = float(nm.get_effective_signal("DA", "D1")[0])
    print(f"Receptor density scaling: effective DA '*'={eff_star:.4f}, effective DA 'D1'={eff_d1:.4f} (D1 density=2.0)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
