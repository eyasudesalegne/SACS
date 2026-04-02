import math

import numpy as np

from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.diagnostics import summarize_proxy_state, predict_anxiety_from_state


def test_proxy_summary_alias_matches():
    # Keep runtime small.
    sim = SimulationWithAnalytics(dt=0.002, duration=0.2, seed=123, neuron_scale=0.2)
    sim.run(run_analytics=False)

    a = summarize_proxy_state(sim)
    b = predict_anxiety_from_state(sim)

    assert set(a.keys()) == set(b.keys())

    for k in a.keys():
        va, vb = a[k], b[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if math.isnan(va) and math.isnan(vb):
                continue
            assert np.isclose(float(va), float(vb), rtol=1e-9, atol=1e-12), f"Mismatch for {k}: {va} vs {vb}"
        else:
            assert va == vb
