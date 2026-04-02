import numpy as np

from brain_sim.neuromodulator import Neuromodulator


def test_neuromod_uptake_controls_decay():
    """Higher uptake rate should produce faster decay for DA (deterministic, no noise)."""
    ext = {"DA": np.zeros(1, dtype=float), "NE": np.zeros(1, dtype=float), "5-HT": np.zeros(1, dtype=float), "ACh": np.zeros(1, dtype=float), "GABA": np.zeros(1, dtype=float)}

    nm_low = Neuromodulator(
        dt=0.1,
        duration=1.0,
        rng=np.random.default_rng(0),
        noise_std=0.0,
        uptake_rates={"DA": 0.1, "NE": 0.1, "5-HT": 0.1},
        sources={"DA": "VTA", "NE": "LC", "5-HT": "DRN"},
        release_gain={"DA": 0.0, "NE": 0.0, "5-HT": 0.0},
    )
    nm_high = Neuromodulator(
        dt=0.1,
        duration=1.0,
        rng=np.random.default_rng(0),
        noise_std=0.0,
        uptake_rates={"DA": 1.0, "NE": 0.1, "5-HT": 0.1},
        sources={"DA": "VTA", "NE": "LC", "5-HT": "DRN"},
        release_gain={"DA": 0.0, "NE": 0.0, "5-HT": 0.0},
    )

    nm_low.concentrations["DA"][:] = 1.0
    nm_high.concentrations["DA"][:] = 1.0

    nm_low.step_dt(ext, stress_input=0.0, dt=1.0, source_activity={"VTA": 0.0})
    nm_high.step_dt(ext, stress_input=0.0, dt=1.0, source_activity={"VTA": 0.0})

    da_low = float(nm_low.concentrations["DA"][0])
    da_high = float(nm_high.concentrations["DA"][0])

    assert da_high < da_low - 1e-6
