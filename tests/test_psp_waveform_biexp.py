import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def test_psp_waveform_biexp_rise_then_decay():
    dt = 1e-3
    nm = Neuromodulator(dt, duration=0.5)

    pop = NeuronSubclass(
        "excitatory",
        1,
        {
            "noise_amp": 0.0,
            "noise_rate": 0.0,
            "tau_ampa_rise": 0.001,
            "tau_ampa_decay": 0.005,
            "tau_nmda_rise": 0.005,
            "tau_nmda_decay": 0.1,
            "tau_gaba_rise": 0.001,
            "tau_gaba_decay": 0.01,
        },
        nm,
        0,
        [0],
    )

    # Single spike arrival into AMPA rise state
    pop.x_ampa[0] += 1.0

    g = [float(pop.g_ampa[0])]
    for _ in range(200):
        pop._update_conductances_biexp(dt)
        g.append(float(pop.g_ampa[0]))

    peak_idx = int(np.argmax(g))
    peak = float(g[peak_idx])

    # Peak occurs after t=0 (rise), then decays
    assert peak_idx > 0
    assert peak > g[0]
    assert g[-1] < 0.5 * peak
    assert g[peak_idx] >= g[peak_idx - 1]
