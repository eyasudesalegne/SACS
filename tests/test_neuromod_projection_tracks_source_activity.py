import numpy as np

from brain_sim.neuromodulator import Neuromodulator


def test_neuromod_projection_tracks_source_activity():
    """Artificially increase source activity and verify DA concentration rises."""
    rng = np.random.default_rng(123)

    nm = Neuromodulator(
        dt=0.05,
        duration=1.0,
        rng=rng,
        noise_std=0.0,
        sources={"DA": "VTA", "NE": "LC", "5-HT": "DRN"},
        release_gain={"DA": 0.5, "NE": 0.0, "5-HT": 0.0},
        uptake_rates={"DA": 0.1, "NE": 0.1, "5-HT": 0.1},
    )

    ext = {k: np.zeros(nm.N, dtype=float) for k in nm.concentrations.keys() if k != "Cort"}

    # Baseline: no release
    nm.step_dt(ext, stress_input=0.0, dt=0.5, source_activity={"VTA": 0.0})
    da0 = float(np.mean(nm.concentrations["DA"]))

    # Pulse VTA activity -> DA release -> DA should rise above baseline
    nm.step_dt(ext, stress_input=0.0, dt=0.5, source_activity={"VTA": 1.0})
    da1 = float(np.mean(nm.concentrations["DA"]))

    assert da1 > da0 + 1e-6
